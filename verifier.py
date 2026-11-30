"""Essais d'intégration sur le PDF, ses figures et un modèle Ollama local."""
import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path
from rag import Retriever, run_agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pdf', type=Path)
    parser.add_argument('--model')
    args = parser.parse_args()
    engine = Retriever(args.pdf, Path('index'))
    figures = [r for r in engine.records if r['kind']=='image']
    assert figures and any(r['kind']=='text' for r in engine.records)
    figure = figures[0]
    image = engine.directory / figure['content']
    tests = [('texte', 'scaled dot-product attention', None), ('image', '', image),
             ('hybride', 'Transformer model architecture', image)]
    for label, query, picture in tests:
        hits = engine.search(query,picture,k=5)
        assert len(hits)==5 and all(-1.001<=h['score']<=1.001 for h in hits)
        if label=='image':
            assert hits[0]['score']>0.99
        print(label, [(h['kind'], h['page'], h['score']) for h in hits])
    if args.model:
        question = ("Recherche la figure correspondante avec retriever_tool en utilisant cette image. "
                    "Explique ce que montre la figure et cite la page.")
        log = io.StringIO()
        with redirect_stdout(log):
            result = run_agent(engine,question,image,args.model)
        trace = log.getvalue()
        print(trace)
        assert result['hits'] and result['answer'].strip() and 'p. ' in result['answer']
        assert 'Synthèse indisponible.' not in result['answer'], result['answer']
        assert all(marker in trace for marker in ('Action','Observation','Réponse')), trace

if __name__ == '__main__':
    main()
