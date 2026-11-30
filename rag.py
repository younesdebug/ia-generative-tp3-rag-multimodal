"""Recherche texte/image avec OpenCLIP, FAISS et un agent LangGraph."""
import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import open_clip
import torch
from PIL import Image
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from extraction import extract


class Retriever:
    def __init__(self, pdf, root):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32', pretrained='openai', force_quick_gelu=True, device=self.device)
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer('ViT-B-32')
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        self.directory = root / 'clip-vit-b32-openai-quickgelu-v2' / digest
        metadata = self.directory / 'passages.json'
        database = self.directory / 'vecteurs.faiss'
        if metadata.exists() and database.exists():
            self.records = json.loads(metadata.read_text(encoding='utf-8'))
            self.index = faiss.read_index(str(database))
            if self.index.ntotal != len(self.records):
                raise ValueError("Index incomplet. Supprimer le sous-dossier de ce PDF et réindexer.")
            return
        self.records = extract(pdf, self.directory)
        if not self.records:
            raise ValueError('Le PDF ne contient aucun texte ou image exploitable.')
        self.index = None
        for start in range(0, len(self.records), 32):
            group = self.records[start:start+32]
            vectors = [None]*len(group)
            for kind in ('text', 'image'):
                ids = [i for i, r in enumerate(group) if r['kind']==kind]
                if not ids:
                    continue
                items = [group[i]['content'] for i in ids]
                if kind=='image':
                    items = [self.directory / name for name in items]
                for i, vec in zip(ids, self.encode(kind, items)):
                    vectors[i] = vec
            matrix = np.stack(vectors).astype('float32')
            if self.index is None:
                self.index = faiss.IndexFlatIP(matrix.shape[1])
            self.index.add(matrix)
        faiss.write_index(self.index, str(database))
        metadata.write_text(json.dumps(self.records, ensure_ascii=False), encoding='utf-8')

    @torch.inference_mode()
    def encode(self, kind, items):
        if kind == 'text':
            vectors = self.model.encode_text(self.tokenize(items).to(self.device))
        else:
            pixels = []
            for path in items:
                with Image.open(path) as im:
                    pixels.append(self.preprocess(im.convert('RGB')))
            vectors = self.model.encode_image(torch.stack(pixels).to(self.device))
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()

    def search(self, text='', image=None, k=5):
        queries = []
        if text.strip():
            queries.append(self.encode('text', [text]))
        if image:
            queries.append(self.encode('image', [image]))
        if not queries:
            raise ValueError('Fournir une question ou une image.')
        # Poids égaux pour une requête hybride. Produit scalaire = cosinus après normalisation.
        query = np.ascontiguousarray(np.mean(queries, axis=0), dtype='float32')
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, min(max(1,k), self.index.ntotal))
        return [dict(self.records[i], score=round(float(s),4)) for s,i in zip(scores[0],indices[0])]


def run_agent(retriever, question, image, model):
    """Boucle ReAct explicite. Le LLM planifie, le graphe valide la recherche et les citations."""
    from base64 import b64encode
    from io import BytesIO
    from typing import TypedDict
    from langchain_core.messages import HumanMessage
    from langgraph.graph import END, START, StateGraph
    from pydantic import BaseModel, Field

    llm = ChatOllama(model=model, temperature=0, num_predict=240, num_ctx=4096)

    class Plan(BaseModel):
        query: str = Field(description='Short English search query for the paper')
        use_image: bool = Field(description='Include the query figure in visual retrieval')

    class State(TypedDict, total=False):
        query: str
        use_image: bool
        hits: list[dict]
        turns: int
        answer: str

    @tool
    def retriever_tool(query: str, use_image: bool = False) -> str:
        """Find related passages and figures in Attention Is All You Need by English text or an attached image."""
        matches = retriever.search(query, image if use_image else None)
        for match in matches:
            if match['kind']=='image':
                match['page_context'] = ' '.join(r['content'] for r in retriever.records
                    if r['kind']=='text' and r['page']==match['page'])[:1000]
        return json.dumps(matches,ensure_ascii=False)

    def plan(state):
        previous = state.get('query','')
        prompt = ("Prepare a short English query to find evidence in the Transformer paper. "
                  "If an image is available and the user asks about it, request image retrieval. "
                  f"Image available: {bool(image)}. Question: {question}.")
        if previous:
            prompt += f" Previous search was weak. Rephrase: {previous}."
        structured = llm.with_structured_output(Plan,method='json_schema',include_raw=True).invoke(prompt)
        proposed = structured['parsed']
        if proposed and proposed.query.strip():
            query = proposed.query.strip()
            use_image = bool(image and proposed.use_image)
        else:
            query = question.strip() or 'Transformer architecture figure'
            use_image = bool(image)
            print('Plan par défaut : le modèle a renvoyé un plan illisible.')
        print('Action',retriever_tool.name,query,'image',use_image)
        return {'query':query,'use_image':use_image,'turns':state.get('turns',0)+1}

    def retrieve(state):
        raw = retriever_tool.invoke({'query':state['query'],'use_image':state['use_image']})
        hits = json.loads(raw)
        print('Observation',[(h['id'],h['kind'],h['page'],h['score']) for h in hits])
        return {'hits':hits}

    def next_step(state):
        # Le seuil règle la reformulation, sans interpréter le cosinus comme une probabilité.
        if state['turns']<2 and state['hits'][0]['score']<.3:
            return 'planifier'
        return 'repondre'

    def answer(state):
        hits = state['hits'][:4]
        evidence = '\n'.join(f"[{h['id']}, p. {h['page']}] "+
                             h.get('page_context',h['content']) for h in hits)
        instruction = ("Réponds en français en trois phrases. Utilise les preuves suivantes et cite "
                       "la page à l'appui. Si elles sont insuffisantes, dis-le. "
                       f"Question : {question}\nPreuves :\n{evidence}")
        content = [dict(type='text',text=instruction)]
        if image:
            with Image.open(image) as im:
                im.thumbnail((640,640))
                data = BytesIO()
                im.convert('RGB').save(data,format='JPEG')
            encoded = b64encode(data.getvalue()).decode()
            content.append(dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+encoded)))
        def summarize(messages):
            result = llm.invoke(messages).content
            if isinstance(result,str):
                return result.strip()
            return ' '.join(part.get('text','') for part in result if isinstance(part,dict)).strip()

        response = summarize([HumanMessage(content=content)])
        if not response and image:
            print('Nouvel essai de synthèse à partir des extraits et des légendes indexés.')
            response = summarize([HumanMessage(content=instruction)])
        if not response:
            passage = next((h for h in hits if h['kind']=='text'),hits[0])
            excerpt = passage.get('page_context',passage['content'])
            response = f"Synthèse indisponible. Extrait documentaire (p. {passage['page']}) : {excerpt}"
        references = ', '.join(f"{h['id']} (p. {h['page']})" for h in hits)
        return {'answer':response.strip()+'\nSources retrouvées : '+references}

    graph = StateGraph(State)
    graph.add_node('planifier',plan)
    graph.add_node('chercher',retrieve)
    graph.add_node('repondre',answer)
    graph.add_edge(START,'planifier')
    graph.add_edge('planifier','chercher')
    graph.add_conditional_edges('chercher',next_step,{'planifier':'planifier','repondre':'repondre'})
    graph.add_edge('repondre',END)
    result = graph.compile().invoke({'turns':0})
    print('Réponse',result['answer'])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pdf', type=Path)
    p.add_argument('--question', default='')
    p.add_argument('--image', type=Path)
    p.add_argument('--index', type=Path, default=Path('index'))
    p.add_argument('--agent', action='store_true')
    p.add_argument('--model',default='gemma3:4b')
    p.add_argument('-k', type=int,default=5)
    args = p.parse_args()
    retriever = Retriever(args.pdf, args.index)
    if args.agent:
        run_agent(retriever,args.question,args.image,args.model)
    elif args.question or args.image:
        for m in retriever.search(args.question,args.image,args.k):
            print(m['id'],m['score'],f"p.{m['page']}",m['kind'],
                  retriever.directory/m['content'] if m['kind']=='image' else m['content'])
    else:
        print(f'{retriever.index.ntotal} entrées dans {retriever.directory}')

if __name__ == '__main__':
    main()
