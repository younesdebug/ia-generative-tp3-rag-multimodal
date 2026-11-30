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
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from extraction import extract


class Retriever:
    def __init__(self, pdf, root):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32', pretrained='openai', device=self.device)
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer('ViT-B-32')
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        self.directory = root / 'clip-vit-b32-openai-v1' / digest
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
    from base64 import b64encode
    from io import BytesIO
    from langchain_core.messages import HumanMessage

    @tool
    def retriever_tool(query: str, use_image: bool = False) -> str:
        """Retrieve English text and figures from Attention Is All You Need.
        Use a short English query. Set use_image when the user's image should participate.
        Each observation contains an evidence ID, a page, a content type and a cosine score."""
        matches = retriever.search(query, image if use_image else None)
        # Les extraits textuels de la même page donnent du contexte à la figure.
        evidence = []
        for match in matches:
            record = dict(match)
            if record['kind']=='image':
                record['page_context'] = ' '.join(r['content'] for r in retriever.records
                    if r['kind']=='text' and r['page']==record['page'])[:1800]
            evidence.append(record)
        return json.dumps(evidence, ensure_ascii=False)

    agent = create_agent(ChatOllama(model=model, temperature=0), [retriever_tool],
        system_prompt="Tu étudies Attention Is All You Need. Recherche les preuves avec retriever_tool. "
        "Utilise l'image jointe dans la recherche si présente. Cite les identifiants et pages observés. "
        "Tu peux reformuler si les preuves manquent. Signale les incertitudes. Réponds en français.")
    content = [dict(type='text', text=question or "Retrouve la figure correspondante et explique-la.")]
    if image:
        with Image.open(image) as im:
            im.thumbnail((768,768))
            data = BytesIO()
            im.convert('RGB').save(data,format='JPEG')
        content.append(dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+b64encode(data.getvalue()).decode())))
    for update in agent.stream({'messages':[HumanMessage(content=content)]},
                               config={'recursion_limit':16}, stream_mode='updates'):
        for node, state in update.items():
            for msg in state.get('messages', []):
                calls = getattr(msg,'tool_calls',[])
                if calls:
                    print('Action', [(c['name'],c['args']) for c in calls])
                elif node=='tools':
                    hits=json.loads(msg.content)
                    print('Observation', [(h['id'],h['kind'],h['page'],h['score']) for h in hits])
                else:
                    print('Réponse', msg.content)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pdf', type=Path)
    p.add_argument('--question', default='')
    p.add_argument('--image', type=Path)
    p.add_argument('--index', type=Path, default=Path('index'))
    p.add_argument('--agent', action='store_true')
    p.add_argument('--model',default='qwen3-vl:8b')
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
