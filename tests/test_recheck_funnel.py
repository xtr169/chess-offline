# Independent exact UCI tie oracle, no production weights or match scores.
import sys,tempfile,json,hashlib,unittest
from pathlib import Path
import chess,numpy as np,torch
from offchess.encoding import action_id,encode
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ops/autodl-2026-10'));from kd4_label_funnel import diagnose
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Toy(torch.nn.Module):
 def __init__(self,logits):super().__init__();self.table=logits;self.stub=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
 def forward(self,s,m):
  z=np.stack([self.table[b.cpu().numpy().astype(np.uint8).tobytes()] for b in s]);x=torch.tensor(z,device=s.device,dtype=torch.float32);return dict(logits=x,wdl=x.new_zeros((len(x),3)),value=x.new_zeros(len(x)))

def mk(root):
 cache=root/'cache';data=root/'data';cache.mkdir();data.mkdir();table={};rawrows=[];prepared=[];expected=[]
 prefixes=['', 'e2e4','d2d4','e2e4 c7c5','d2d4 g8f6','g1f3','b2b3','b1c3']
 for i,pref in enumerate(prefixes):
  b=chess.Board()
  for u in pref.split():b.push_uci(u)
  s,m=encode(b,white_elo=2400,black_elo=2400);leg={action_id(b,mv):mv.uci() for mv in b.legal_moves}; ids=sorted(leg);uc=sorted(ids,key=lambda a:leg[a]); xpair=next(((x,y) for x in uc for y in uc if x>y and leg[x]<leg[y]),None); assert xpair
  # On rows 3 and 5 the desired choice wins a UCI tie but would lose the stored-slot tie.
  raw,ch=(xpair[1],xpair[0]) if i%2 else xpair; h=next(x for x in uc if x not in (raw,ch)); gate=[1.,1.,.1,.5,.5,.5,.1,0.][i];a=[ch,raw,raw,h,h,h,raw,raw][i];ch=raw if i==7 else ch
  legal=np.full(256,-1,np.int16);legal[:len(ids)]=ids; P=np.zeros(256,np.float32);ri=ids.index(raw);ci=ids.index(ch);hi=ids.index(a);P[ri]=.625
  if ci!=ri:P[ci]=.375
  else:P[ri]=1
  switched=P.copy();switched[ri],switched[ci]=P[ri]+gate*(P[ci]-P[ri]),P[ci]+gate*(P[ri]-P[ci]);target=.75*switched;target[hi]+=.25
  net=np.full(4352,-8.,np.float32);net[raw]=0 if i in (0,2,3,4,5,7) else 2;net[ch]=1 if i in (0,2,5,7) else (0 if i in (3,4) else -1)
  def best(arr):return min([key for key in ids if arr[key]==max(arr.values())],key=lambda a:leg[a]);
  if raw!=ch:expected.append((best(dict(zip(ids,target[:len(ids)])))==ch,best({key:net[key] for key in ids})==ch))
  table[s.tobytes()]=net; cand=[raw]+[v for v in [ch,*uc] if v!=raw];cand=list(dict.fromkeys(cand))[:4];q=np.array([((.1 if gate>=1 else .05*gate) if z==ch and raw!=ch else 0) for z in cand],np.float32)
  prepared.append(dict(s=s,m=m,legal=legal,a=np.int16(a),prior=P,raw=np.int16(raw),choice=np.int16(ch),gate=np.float32(gate),cand=np.asarray(cand,np.int16),q=q,win=np.zeros(4,bool),source_shard=np.int64(0),source_row=np.int64(i+3),game_hash=np.int64(i)))
  rawrows.append(dict(root=chess.STARTING_FEN,prefix=pref,legal=legal,s=s,m=m,a=a,game_hash=i))
 def write(path,rows):np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
 src=data/'train-000000.npz';write(src,[*rawrows[:3],*rawrows]); manifest=data/'manifest.json';manifest.write_text(json.dumps({'splits':{'train':[src.name],'val':[],'test':[]},'shard_sha256':{src.name:sha(src)}}));part=cache/'part-00000.npz';write(part,prepared);m=dict(count=8,changed=7,positive_gate=7,seed=20261205,manifest_sha256=sha(manifest),used_shards=[dict(index=0,file=src.name,n=8,sha256=sha(src))],parts=[dict(file=part.name,n=8,sha256=sha(part))]);(cache/'cache.json').write_text(json.dumps(m));return table,cache,data,expected
class TestRecheckFunnel(unittest.TestCase):
 def test_native_uci_ties_and_partial_source_shard(self):
  with tempfile.TemporaryDirectory() as path:
   rt=Path(path);table,ca,da,exp=mk(rt);p=rt/'diag.json';result=diagnose(Toy(table).eval().requires_grad_(False),ca,da,p,device='cpu',amp=False,formal=False)
   self.assertEqual(json.loads(p.read_text()),result)
   self.assertEqual(result['teacher_changed'],len(exp));self.assertEqual(result['teacher_unchanged'],1)
   self.assertEqual(result['teacher_choice']['student']['first'],sum(s for t,s in exp))
   self.assertEqual(result['teacher_choice']['label']['first'],sum(t for t,s in exp))
   self.assertGreater(result['teacher_choice']['label']['tied_max'],0)
   self.assertEqual(result['funnel'],dict(both_first=sum(t and s for t,s in exp),neither=sum(not(t or s) for t,s in exp),student_first_but_not_label=sum(s and not t for t,s in exp),label_first_but_not_student=sum(t and not s for t,s in exp)))
