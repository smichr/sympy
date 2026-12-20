"""Static syntax census of .subs call sites in the installed source tree.

AI-assisted (GPT-6.2). Counts syntax only: does not infer runtime types
or guarantee a receiver is a SymPy Basic. Dynamic evaluation is separate.
"""
import ast
from pathlib import Path
from collections import Counter
import sympy

root=Path(sympy.__file__).resolve().parent
kinds=Counter()
modules=Counter()
for p in sorted(root.rglob('*.py')):
    rel=p.relative_to(root)
    if any(part in ('tests','testing','benchmarks','__pycache__') for part in rel.parts):
        continue
    tree=ast.parse(p.read_text(encoding='utf-8'),filename=str(rel))
    for n in ast.walk(tree):
        if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Attribute) or n.func.attr!='subs':
            continue
        if n.keywords:
            kind='keyword options'
        elif len(n.args)==2:
            kind='two positional'
        elif len(n.args)==1:
            a=n.args[0]
            if isinstance(a,ast.Dict):
                kind='literal dict'
            elif isinstance(a,ast.DictComp):
                kind='dict comprehension'
            elif isinstance(a,(ast.List,ast.Tuple,ast.ListComp,ast.Set,ast.SetComp,ast.GeneratorExp)):
                kind='literal sequence/iterable'
            else:
                kind='one other argument (runtime type unknown)'
        else:
            kind='other signature'
        kinds[kind]+=1
        modules[rel.parts[0]]+=1
print('SymPy',sympy.__version__,sympy.__file__)
print('total',sum(kinds.values()))
for k,n in kinds.most_common():
    print(k,n)
print('modules')
for k,n in modules.most_common():print(k,n)
