import argparse, csv, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from models import build_model

class GameBatches(Sampler):
    def __init__(self, rows, games, size, shuffle, seed):
        self.rows=rows; self.size=size; self.shuffle=shuffle; self.seed=seed; self.epoch=0
        groups={}
        for i,r in enumerate(rows): groups.setdefault(games[r],[]).append(i)
        self.groups=list(groups.values())
    def __len__(self): return (len(self.groups)+self.size-1)//self.size
    def __iter__(self):
        order=np.arange(len(self.groups))
        if self.shuffle: np.random.default_rng(self.seed+self.epoch).shuffle(order)
        for start in range(0,len(order),self.size):
            yield [i for g in order[start:start+self.size] for i in self.groups[g]]

class Inputs:
    def __init__(self,path,season):
        with np.load(path,allow_pickle=False) as z: self.a={k:z[k] for k in z.files}
        a=self.a
        historical=np.flatnonzero(a['seasons']<season)
        dates=np.unique(a['dates'][historical]); cutoff=dates[int(.8*len(dates))]
        self.train=historical[a['dates'][historical]<cutoff]
        self.val=historical[a['dates'][historical]>=cutoff]
        self.test=np.flatnonzero(a['seasons']==season)
        assert len(self.train) and len(self.val) and len(self.test)
        expected={'2022-23':(11977,3831,23440),'2023-24':(30527,8721,23775),'2024-25':(49192,13831,23901),'2025-26':(68420,18504,24378)}
        assert (len(self.train),len(self.val),len(self.test))==expected[season], 'Split differs from baseline.'
        self.prepare(self.train)
    def prepare(self,rows):
        a=self.a
        self.si=SimpleImputer(strategy='median'); self.ss=StandardScaler()
        self.ss.fit(self.si.fit_transform(a['static'][rows])); self.static=self.ss.transform(self.si.transform(a['static'])).astype('float32')
        self.hs=StandardScaler(); self.hs.fit(a['history'][a['history_dates']<a['dates'][rows].max()]); self.history=self.hs.transform(a['history']).astype('float32')
        assert self.static.shape==a['static'].shape and np.isfinite(self.static).all() and np.isfinite(self.history).all()
    def collate(self,batch):
        a=self.a; r=np.asarray(batch,dtype=np.int64); last=a['target_last'][r]; own=a['own'][r]; opp=a['opp'][r]; k=own.shape[1]
        endpoints=np.concatenate([last[:,None],own,opp],1)
        unique,inv=np.unique(endpoints,return_inverse=True); inv=inv.reshape(endpoints.shape)
        seq=a['inclusive'][np.maximum(unique,0)].copy(); seq[unique<0]=-1
        mask=seq>=0; x=self.history[np.maximum(seq,0)].copy(); x[~mask]=0
        result=dict(rows=r,sequences=x,sequence_mask=mask,target_lookup=inv[:,0],static=self.static[r],ema=a['ema'][r],y=a['y'][r],target_recency=np.log1p(a['dates'][r]-a['history_dates'][last]).astype('float32'))
        for side,lookup,ids in [('own',inv[:,1:1+k],own),('opp',inv[:,1+k:],opp)]:
            result.update({side+'_lookup':lookup,side+'_mask':ids>=0,side+'_recency':a[side+'_recency'][r]})
        return {k:torch.from_numpy(v) for k,v in result.items()}
    def loader(self,rows,args,shuffle):
        sampler=GameBatches(rows,self.a['games'],args.games_per_batch,shuffle,args.seed)
        return DataLoader(rows,batch_sampler=sampler,collate_fn=self.collate,num_workers=0)

def epoch(model,loader,device,opt=None):
    model.train(opt is not None); sse=sae=n=0
    with torch.set_grad_enabled(opt is not None):
        for b in loader:
            b={k:v.to(device) for k,v in b.items()}; pred=model(b); err=pred-b['y']; loss=err.square().mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            if opt is not None:
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); opt.step()
            sse+=err.detach().square().sum().item(); sae+=err.detach().abs().sum().item(); n+=len(pred)
    return sse/n,sae/n

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)

def write_csv(path,records):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    tmp.replace(path)

@torch.inference_mode()
def predict(model,loader,device):
    model.eval(); rows=[]; preds=[]
    for b in loader:
        rows.append(b['rows'].numpy()); preds.append(model({k:v.to(device) for k,v in b.items()}).cpu().numpy())
    return np.concatenate(rows),np.concatenate(preds)

def save_predictions(path,data,rows,pred):
    a=data.a
    assert np.isfinite(pred).all()
    with path.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['player_id','game_id','season','pts','ema10','rotation_eligible','prediction'])
        w.writerows(zip(a['players'][rows],a['games'][rows],a['seasons'][rows],a['y'][rows],a['ema'][rows],a['rotation'][rows],pred))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('deep_runs')); p.add_argument('--model',choices=['shallow','deep'],required=True); p.add_argument('--season',default='2025-26',choices=['2022-23','2023-24','2024-25','2025-26']); p.add_argument('--device',default='auto'); p.add_argument('--threads',type=int,default=4); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=100); p.add_argument('--patience',type=int,default=15); p.add_argument('--lr',type=float,default=.001); p.add_argument('--weight-decay',type=float,default=.001); p.add_argument('--dropout',type=float,default=.2); p.add_argument('--games-per-batch',type=int,default=6); p.add_argument('--resume',action='store_true'); p.add_argument('--refit-test',action='store_true',help='Explicitly enable historical refit and development backtest'); args=p.parse_args()
    torch.set_num_threads(args.threads); seed_all(args.seed)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    data=Inputs(args.data,args.season); a=data.a
    out=args.out/f'{args.season}_{args.model}_seed{args.seed}'; out.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('resume','refit_test')}; config['data_sha256']=hashlib.sha256(args.data.read_bytes()).hexdigest(); config['resolved_device']=str(device)
    cp=out/'last.pt'
    if cp.exists() and not args.resume: raise SystemExit(f'{cp} exists; use --resume or different --out')
    if args.resume and not cp.exists(): raise SystemExit('No checkpoint to resume')
    model=build_model(args.model,a['history'].shape[1],a['static'].shape[1],args.dropout).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=3,threshold=1e-4,threshold_mode='abs',min_lr=1e-5)
    tr=data.loader(data.train,args,True); va=data.loader(data.val,args,False)
    records=[]; best=float('inf'); best_epoch=0; wait=0; start=1; best_state=None
    if args.resume:
        c=torch.load(cp,map_location='cpu',weights_only=False) # only load your own trusted checkpoints
        if c['config']!=config: raise SystemExit('Resume configuration differs; use original arguments')
        model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler']); records=c['records']; best=c['best']; best_epoch=c['best_epoch']; wait=c['wait']; start=c['epoch']+1; best_state=c['best_state']; torch.set_rng_state(c['rng']);
        if device.type=='cuda': torch.cuda.set_rng_state_all(c['cuda_rng'])
    (out/'config.json').write_text(json.dumps(config,indent=2))
    ema=float(np.mean((a['y'][data.val]-a['ema'][data.val])**2))
    print(f'{args.model} | {device} | parameters={sum(x.numel() for x in model.parameters()):,} | train={len(data.train):,} val={len(data.val):,} | val EMA MSE={ema:.5f}',flush=True)
    for e in range(start,args.epochs+1):
        if wait>=args.patience: break
        t=time.perf_counter(); tr.batch_sampler.epoch=e-1; lr=opt.param_groups[0]['lr']; tm,ta=epoch(model,tr,device,opt); vm,vma=epoch(model,va,device); sched.step(vm)
        if vm<best:
            best=vm; best_epoch=e; wait=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: wait+=1
        records.append(dict(epoch=e,train_mse=tm,val_mse=vm,train_mae=ta,val_mae=vma,lr=lr,seconds=time.perf_counter()-t))
        atomic_save(dict(config=config,epoch=e,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),records=records,best=best,best_epoch=best_epoch,wait=wait,best_state=best_state,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None),cp)
        write_csv(out/'history.csv',records)
        print(f'{e:03d} train={tm:.5f} val={vm:.5f} best={best:.5f} (epoch {best_epoch}) lr={lr:.2g} time={records[-1]["seconds"]:.1f}s',flush=True)
    if best_state is None: raise RuntimeError('No completed epochs')
    model.load_state_dict(best_state); atomic_save(best_state,out/'best.pt'); write_csv(out/'history.csv',records)
    rows,pred=predict(model,va,device); assert np.array_equal(np.sort(rows),np.sort(data.val)); save_predictions(out/'validation_predictions.csv',data,rows,pred)
    summary=dict(best_epoch=best_epoch,val_mse=best,val_ema_mse=ema)
    if args.refit_test:
        # Replay the validation-selected LR trajectory on all earlier seasons; no test-based scheduling.
        historical=np.concatenate([data.train,data.val]); data.prepare(historical); seed_all(args.seed); model=build_model(args.model,a['history'].shape[1],a['static'].shape[1],args.dropout).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay); loader=data.loader(historical,args,True)
        for e in range(best_epoch):
            loader.batch_sampler.epoch=e
            for group in opt.param_groups: group['lr']=records[e]['lr']
            tm,_=epoch(model,loader,device,opt); print(f'Refit {e+1}/{best_epoch} train={tm:.5f}',flush=True)
        rows,pred=predict(model,data.loader(data.test,args,False),device); assert np.array_equal(np.sort(rows),np.sort(data.test)); save_predictions(out/'test_predictions.csv',data,rows,pred); atomic_save(model.state_dict(),out/'refit.pt'); summary['test_mse']=float(np.mean((a['y'][rows]-pred)**2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(summary,flush=True)

if __name__=='__main__': main()
