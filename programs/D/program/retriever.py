"""Question-kind conditioned translation retrieval with cross-fitted statistics. No neural components, no gradient descent."""
from train import *
from attach import *

def fit(corpus, train_dir, out, seed):
    compile_to(out)
    train(corpus, train_dir, out, seed, **json.loads(os.environ.get('NR_DEV', '{}')))

def build(corpus, model, index):
    compile_to(index)
    m = {f.stem: np.load(f) for f in Path(model).glob('*.npy')}
    words = lambda k: unpack(m[k + '_b'], m[k + '_o'])
    d = Path(index)
    W = World(tokenise(corpus, '.'), dict(stems=words('stems'), ctx=words('ctx'), bigs=list(zip(words('big1'), words('big2')))))
    log('corpus', W.N, 'documents')
    E, o = attach(W, m)
    W.save(d)
    for k, v in o.items():
        np.save(d / f'm_{k}.npy', v)

def load(model, index):
    use(Path(index) / 'nr.so')
    d = Path(index)
    return Searcher(World.load(d), {f.stem[2:]: np.load(f) for f in d.glob('m_*.npy')}).ask
