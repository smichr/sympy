"""Historical MORPH regression fixtures, independent of prior engines.
AI-assisted (GPT-6.2). The arithmetic expression fixture is separated from executable code.
"""
import ast
import operator
from pathlib import Path
from random import Random
import sympy as s

def random_poly(rng,xs,n):
    terms=[]
    for _ in range(n):
        v=rng.choice((-3,-2,-1,0,1,2,s.Rational(1,3)))
        for x in rng.sample(xs,rng.randint(0,min(4,len(xs)))):
            v*=x**rng.randint(1,4)
        terms.append(v)
    return s.Add(*terms)

def reported_poly(full):
    # Reproduce only the arithmetic expression reported in #22240, not
    # the reporter's executable script. Interpret a restricted AST.
    x,y,z=s.symbols('x y z')
    cs=s.symbols('uk_:84')
    env={a.name:a for a in (x,y,z,*cs)}
    ops={ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Pow:operator.pow}
    def expression(node):
        if isinstance(node,ast.Name):
            return env[node.id]
        if isinstance(node,ast.Constant) and type(node.value) is int:
            return s.Integer(node.value)
        if isinstance(node,ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](expression(node.left),expression(node.right))
        if isinstance(node,ast.UnaryOp) and type(node.op) is ast.USub:
            return -expression(node.operand)
        raise ValueError(ast.dump(node))
    path=Path(__file__).with_name('issue22240_expr.txt')
    e=expression(ast.parse(path.read_text(),mode='eval').body)
    if full:
        ds=[{c:s.S(int(i==j)) for i,c in enumerate(cs)} for j in range(84)]
    else:
        ds=partial_maps(cs)
    return e,ds

def random_cases(seed,n):
    rng=Random(seed)
    xs=s.symbols('x:12')
    vs=[0,1,-1,2,-2,s.Rational(1,3),s.Rational(-2,3)]
    for j in range(n):
        k=j%15
        if k==0:
            e=random_poly(rng,xs,rng.randint(2,12))
        elif k==1:
            a,z=xs[:2]
            e=z*s.Add(*(rng.choice(vs)*x+rng.choice(vs)*a*x for x in xs[2:]))
        elif k==2:
            req,res=xs[:4],xs[4:]
            e=s.Add(*(random_poly(rng,req,4)*random_poly(rng,res,1) for _ in range(4)))
        elif k==3:
            a,b,c,u,v,w,x,y,z,t=xs[:10]
            e=(a+1)*(b+c*(a+1))*(1+u*v)+w*(a+b)+z*(x+y)
        elif k==4:
            poly=random_poly(rng,xs[:5],4)+1
            e=random_poly(rng,xs[5:],3)*poly+xs[0]*poly
        else:
            a,b,c,d,u,v=xs[:6]
            p=random_poly(rng,xs[6:],rng.randint(2,6))+3
            if k==5:
                child=p+a*xs[6]
                e=u*b*child+u*c*child+v
            elif k==6:
                e=u*(p+a*xs[6])-u*(p+b*xs[6])+v
            elif k==7:
                e=u*(p+a*xs[6])*(b+c)+v
            elif k==8:
                mid=u*(p+a*xs[6])+v
                e=b*d*mid+c*d*mid+xs[-1]
            elif k==9:
                mid=u*(p+a*xs[6])-u*(p+b*xs[6])+v
                e=d*mid+xs[-1]
            elif k==10:
                mid=u*(p+a*xs[6])+v
                e=d*(mid*(b+c)+xs[6])+xs[-1]
            elif k==11:
                e=u*(p+a*xs[6])-u*p+v
            elif k==12:
                e=u*b*p-u*c*(p+a*xs[6])+v
            elif k==13:
                e=u*(p+a*xs[6])+u*(p+b*xs[6])+v
            else:
                q=random_poly(rng,xs[6:],rng.randint(2,6))+3
                e=u*(p+a*xs[6])-u*(q+b*xs[6])+v
        ds=[]
        if k>=5:
            a,b,c,d,u,v=xs[:6]
            ds += [{a:1,b:1,c:-1},{a:-1,b:-1,c:1},{a:0,b:0,c:0},
                   {a:0,b:1,c:1},{a:2,b:2,c:2}]
        for _ in range(3):
            keys=rng.sample(xs,rng.randint(1,len(xs)))
            ds.extend({x:rng.choice(vs) for x in keys} for _ in range(2))
        ds.append(ds[0])
        yield e,ds

def wide_cases(seed,n):
    """Vary exact outer keys, powers, child collapse and zero across views."""
    rng=Random(seed)
    xs=s.symbols('x:96')
    a,b,c,u,v,w,y,z=s.symbols('a b c u v w y z')
    vs=(0,1,-1,2,s.Rational(2,3),s.Rational(-1,2))
    for j in range(n):
        width=rng.choice((24,32,48,64,96))
        bases=rng.sample(xs,width)
        prefix=s.Mul(*(x**rng.randint(1,4) for x in bases))
        left=a*y+z+(1 if j%3 else 0)
        right=b*y+w+2
        if j%4==0:
            expr=prefix*u*left*right+v
        elif j%4==1:
            # Two changed parent terms, possible exact key collision.
            expr=prefix*u*(a*y+z+1)-prefix*u*(b*y+z+1)+v
        elif j%4==2:
            expr=prefix*left*right+u*(a*y+w)+v
        else:
            expr=prefix*u*left+prefix*v*right+w
        first,second=rng.sample(bases,2)
        d={a:rng.choice(vs),b:rng.choice(vs),first:rng.choice(vs)}
        ds=[d,{**d,first:0},{**d,first:s.Rational(2,3)},
            {a:1,b:1,second:-2},{**d,s.Symbol('absent'):1},
            {a:0,b:0,y:0},d]
        if j%8==0:
            ds.append({a:1,**{t:rng.choice(vs[1:]) for t in bases[:width//2]}})
        yield expr,ds

def dense_cases(seed,n):
    """Force medium sized, narrow nonflat publications, not just key oracles."""
    rng=Random(seed)
    a,b,c,x,y,z=s.symbols('a b c x y z')
    us=s.symbols('u:40')
    vs=(s.Integer(-2),s.Integer(-1),s.S.One,s.Integer(2),s.Rational(2,3),s.Rational(-1,2))
    for j in range(n):
        terms=[]
        for i in range(rng.randint(16,32)):
            flat=us[i]*x**rng.randint(1,4) if i%3 else us[i]
            left=a*x+b*y+z+rng.randint(1,4)
            right=c*y+z+2
            terms.append(rng.choice(vs)*flat*left*(right if i%4==0 else 1))
            if i%7==0:
                terms.append(-flat*(a*x+b*y+z+2))
        e=s.Add(*terms)+s.Add(*us[:5])+3
        d={a:rng.choice(vs),b:rng.choice(vs)}
        ds=[d,{a:0,b:0},{a:0,b:0,z:0},
            {a:s.Rational(2,3),b:-1,c:1},
            {a:1,us[j%len(us)]:0},{b:-2,x:1},d]
        yield e,ds


def partial_maps(keys):
    rng=Random(3219)
    out=[]
    for _ in range(12):
        subset=rng.sample(keys,42)
        out.append({k:s.Rational(rng.randint(-2,2),rng.randint(1,3)) for k in subset})
    return out


def anchored_cases(seed,n):
    """Deliberately hit the partial-structure certificate rather than fallback."""
    rng=Random(seed)
    a=s.symbols('a:8')
    u=s.symbols('u:12')
    vals=(0,1,-1,2,-2,s.Rational(3,4),s.Rational(-2,3))
    for _ in range(n):
        terms=[]
        for i in range(rng.randint(3,10)):
            child=random_poly(rng,a,rng.randint(3,8))
            # Unique immutable anchor; coefficient factors can overlap
            # the child's symbols. Child can collapse or disappear.
            terms.append(u[i]**rng.randint(1,4)*a[i%8]**rng.randint(0,3)*child)
        e=s.Add(*terms)+rng.randint(-3,3)
        ds=[]
        for _ in range(6):
            keys=rng.sample(a,rng.randint(1,7))
            ds.append({k:rng.choice(vals) for k in keys})
        yield e,ds
