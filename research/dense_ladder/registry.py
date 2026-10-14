"""Official Qwen3 checkpoints, pinned from upstream on 2026-10-08."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Node:
    name: str
    model_id: str
    revision: str
    size_b: float
    variant: str
    layers: int
    rope_theta: float = 1_000_000.0

    def record(self):
        return asdict(self)


_PINS = [
    ('H0.6', '0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca', .6, 28),
    ('H1.7', '1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e', 1.7, 28),
    ('H4', '4B', '1cfa9a7208912126459214e8b04321603b3df60c', 4, 36),
    ('H8', '8B', 'b968826d9c46dd6066d109eabc6255188de91218', 8, 36),
    ('H14', '14B', '40c069824f4251a91eefaf281ebe4c544efd3e18', 14, 40),
    ('H32', '32B', '9216db5781bf21249d130ec9da846c4624c16137', 32, 64),
    ('B0.6', '0.6B-Base', 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd', .6, 28),
    ('B1.7', '1.7B-Base', 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1', 1.7, 28),
    ('B4', '4B-Base', '906bfd4b4dc7f14ee4320094d8b41684abff8539', 4, 36),
    ('B8', '8B-Base', '49e3418fbbbca6ecbdf9608b4d22e5a407081db4', 8, 36),
    ('B14', '14B-Base', '0b0bd3732e2c374d483664439ea334928b65f304', 14, 40),
    ('I4', '4B-Instruct-2507', 'cdbee75f17c01a7cc42f958dc650907174af0554', 4, 36),
]
NODES = {name: Node(name, 'Qwen/Qwen3-' + suffix, revision, size,
                   'base' if name.startswith('B') else
                   'instruct-2507' if name == 'I4' else 'hybrid-posttrained',
                   layers, 5_000_000.0 if name == 'I4' else 1_000_000.0)
         for name, suffix, revision, size, layers in _PINS}
SIZES = ('H0.6', 'H1.7', 'H4', 'H8', 'H14', 'H32')
# The first sweep trains both directions of each adjacent rung. All other
# matrix cells remain unmeasured; this is not an all-pairs training claim.
TRAIN_EDGES = [(a, b) for left, right in zip(SIZES, SIZES[1:])
               for a, b in ((left, right), (right, left))]


def variants(name):
    node = NODES[name]
    return [other.name for other in NODES.values() if other.size_b == node.size_b]


def evaluation_edges():
    """Each trained edge plus every compatible weight-variant substitution."""
    return [dict(source=s, target=t, train_source=a, train_target=b,
                 regime='trained_pair' if (s, t) == (a, b)
                 else 'zero_shot_weight_variant')
            for a, b in TRAIN_EDGES for s in variants(a) for t in variants(b)]
