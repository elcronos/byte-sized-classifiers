from numpy import *
key=b"u},uvXjNIbRy5]z{[fw.vefl^]%.fn=`W8*,1-`&%SB e!"
a=bytes(i for i in range(32,127) if i not in (34,92))
n=0
for c in key[::-1]:n=n*93+a.index(c)
w=zeros(54,dtype=int64)
for i in range(54):
 if i not in (0,2,23,26):
  k=93 if i%6<3 else 40;r=n%k;n//=k
  w[i]=a[r if i%6<3 else r*93//40+1]
w[23]=w[22]
W=w**c_[11:21]/2.**63
def f(x):
 d=gradient
 return fft.irfftn(x*d(d(x))).T[:3,:3].flatten()
z=X.astype('f')
u=arange(28,dtype='f')-13.5
m=z.sum()+.01
y=z.sum(1)@u/m
x=z.sum(0)@u/m
v=u-y
h=u-x
t=z.sum(1)@v**2/m
s=v@z@h/m/(t+.1)
b=z.sum(0)@h**2/m-s*s*t
V=u*sqrt(.5+t/54)
R=clip(V[:,None]+13.5+y,0,26.9999)
C=clip(u*sqrt(.4+.6*maximum(b,4)/14)+(V*s+13.5+x)[:,None],0,26.9999)
i=R.astype(int)
j=C.astype(int)
r=R-i
c=C-j
Z=(z[i,j]*(1-c)+z[i,j+1]*c)*(1-r)+(z[i+1,j]*(1-c)+z[i+1,j+1]*c)*r
q=-W@(f(X)+1.5*f(Z))/220
M=X<128
o=zeros_like(M)
o[[0,-1]]=1
o[:,[0,-1]]=1
for _ in range(30):
 for A,B in [(o,M),(o[::-1],M[::-1]),(o.T,M.T),(o.T[::-1],M.T[::-1])]:
  A[1:]|=A[:-1]
  A&=B
H=M&~o
a,b,d=[int(k.sum()) for k in (H[:12],H[16:],H[12:16])]
t=a>1
l=b>1
e=t and l
g=(sqrt(a)+sqrt(b)+sqrt(d)<=1)*.5
q[8]+=1.5*e-g
q[0]+=(d>=9)+.5*e-g
q[9]+=1.5*(t and not l)-g
q[6]+=(l and not t)-g
q[2]+=.5*(l and not t)
p=argmax(q)