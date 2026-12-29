# Map over arrays in a pytree

Use [`ar.tree_map`](#tree_map) with `is_leaf=ar.is_array` to transform
only arrays inside nested dictionaries, lists and tuples. Other values
stay in place.

```python
import autoray as ar
import numpy as np

tree = {"xs": [np.ones(2), np.ones(3)], "label": "sample"}
shapes = ar.tree_map(ar.shape, tree, is_leaf=ar.is_array)
assert shapes == {"xs": [(2,), (3,)], "label": "sample"}
```

To hand the arrays to a function expecting a flat sequence, save a
reference tree with [`tree_flatten`](#tree_flatten). Return one value
per selected leaf in the same order.

```python
leaves, ref = ar.tree_flatten(tree, is_leaf=ar.is_array, get_ref=True)
sums = ar.tree_unflatten([x.sum() for x in leaves], ref)
assert sums == {"xs": [2, 3], "label": "sample"}
```

Subclasses of these containers are rebuilt as the plain type, so a
`namedtuple` becomes a `tuple`. To keep a type, or to support your own
container, give [`tree_register_container`](#tree_register_container) a map,
an iterator and an apply function.

```python
from autoray.autoray import tree_register_container


class Params:
    def __init__(self, data):
        self.data = data


tree_register_container(
    Params,
    lambda f, t, is_leaf: Params(ar.tree_map(f, t.data, is_leaf)),
    lambda t, is_leaf: ar.tree_iter(t.data, is_leaf),
    lambda f, t, is_leaf: ar.tree_apply(f, t.data, is_leaf),
)
doubled = ar.tree_map(lambda x: 2 * x, Params([1, 2]))
assert isinstance(doubled, Params) and doubled.data == [2, 4]
```

Use [`tree_iter`](#tree_iter) to iterate without rebuilding the tree,
or [`tree_apply`](#tree_apply) for side effects.
