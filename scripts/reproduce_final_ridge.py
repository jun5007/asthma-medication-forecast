"""표준 라이브러리만으로 Ridge FS1을 다시 구현해 저장된 2025 예측과 대조한다 (읽기 전용).

사용법: python scripts/reproduce_final_ridge.py <data/와 outputs/가 있는 폴더>
"""
import csv, math, statistics as st, sys
R=sys.argv[1]
rd=lambda p:list(csv.DictReader(open(R+p,encoding='utf-8-sig')))
base=rd('/data/processed/national_j45_modeling_base_v2_novel_features.csv')
by={}
for r in base: by.setdefault(r['region_id'],[]).append(r)
rows=[]
for g,rs in by.items():
    rs.sort(key=lambda r:r['year_month']); u=[float(r['R03AK_usage_per_1000']) for r in rs]; j=[float(r['j45_patients_per_1000']) for r in rs]
    for i,r in enumerate(rs[:-1]):
        lag=lambda s,k:s[i-k] if i>=k else None; roll=lambda w:sum(u[i-w+1:i+1])/w if i>=w-1 else None
        y,m=map(int,r['year_month'].split('-'))
        x=[u[i],lag(u,1),lag(u,2),lag(u,3),lag(u,12),roll(3),roll(6),roll(12),(y-2018)*12+m-1,j[i],lag(j,1),lag(j,2),lag(j,3),lag(j,12)]
        rows.append((g,rs[i+1]['year_month'],m,x,u[i+1]))
tr=[r for r in rows if r[1]<='2023-12']; assert len(tr)==1207
K=len(tr[0][3]); med=[st.median([r[3][k] for r in tr if r[3][k] is not None]) for k in range(K)]
ind=[k for k in range(K) if any(r[3][k] is None for r in tr)]
raw=lambda r:[med[k] if v is None else v for k,v in enumerate(r[3])]+[float(r[3][k] is None) for k in ind]
T=[raw(r) for r in tr]; P=len(T[0]); mu=[sum(t[k] for t in T)/len(T) for k in range(P)]; sd=[math.sqrt(sum((t[k]-mu[k])**2 for t in T)/len(T)) or 1 for k in range(P)]
G=sorted(by)
vec=lambda r:[(v-mu[k])/sd[k] for k,v in enumerate(raw(r))]+[float(r[0]==g) for g in G]+[float(r[2]==m) for m in range(1,13)]
X=[vec(r) for r in tr]; Y=[r[4] for r in tr]; D=len(X[0]); xm=[sum(x[k] for x in X)/len(X) for k in range(D)]; ym=sum(Y)/len(Y)
X=[[x[k]-xm[k] for k in range(D)] for x in X]
A=[[sum(x[a]*x[b] for x in X)+(a==b) for b in range(D)]+[sum(x[a]*(y-ym) for x,y in zip(X,Y))] for a in range(D)]
for c in range(D):
    p=max(range(c,D),key=lambda q:abs(A[q][c])); A[c],A[p]=A[p],A[c]
    for q in range(D):
        if q!=c:
            f=A[q][c]/A[c][c]; A[q]=[v-f*w for v,w in zip(A[q],A[c])]
w=[A[k][D]/A[k][k] for k in range(D)]
pred=lambda r:ym+sum(a*(v-m) for a,v,m in zip(w,vec(r),xm))
def met(e,y): m=sum(y)/len(y); s=sum(v*v for v in e); return math.sqrt(s/len(e)),sum(map(abs,e))/len(e),1-s/sum((v-m)**2 for v in y),sum(e)/len(e)
cal=[r for r in rows if '2024-01'<=r[1]<='2024-12']; te=[r for r in rows if r[1]>='2025-01']
ce=sorted(abs(r[4]-pred(r)) for r in cal); q90,q95=ce[math.ceil(205*.9)-1],ce[math.ceil(205*.95)-1]
E=[r[4]-pred(r) for r in te]; print('재구현 2025 RMSE/MAE/R2/bias',met(E,[r[4] for r in te])); print('q90,q95',q90,q95)
print('coverage90/95',sum(abs(e)<=q90 for e in E)/204,sum(abs(e)<=q95 for e in E)/204)
sv={(r['region_id'],r['target_month']):r for r in rd('/outputs/final_test/final_test_2025_predictions.csv')}
print('저장 예측과 최대 차이',max(abs(pred(r)-float(sv[r[0],r[1]]['prediction'])) for r in te),'건수',len(sv))
print('Persistence RMSE',met([r[4]-r[3][0] for r in te],[r[4] for r in te])[0])
