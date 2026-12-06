import argparse
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

from . import FEATURES, load_data, standardize, fit_perceptron, predict, metrics, feature_importance, write_csv


def main():
    parser = argparse.ArgumentParser(description='Двухслойный перцептрон для logP')
    parser.add_argument('--data', default='lipo.csv')
    parser.add_argument('--output', default='results')
    parser.add_argument('--eps', type=float, default=.03)
    parser.add_argument('--delta', type=float, default=.005)
    parser.add_argument('--max-iter', type=int, default=20000)
    parser.add_argument('--decay', type=float, default=.0001)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.decay <= 0:
        parser.error('--decay должен быть положительным')
    names,x,y = load_data(args.data)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    mean,scale=standardize(x); z=(x-mean)/scale
    order=np.random.default_rng(args.seed).permutation(len(y))
    test=order[:int(np.ceil(.2*len(y)))]; train=order[len(test):]
    tm,ts=standardize(x[train]); ztr=(x[train]-tm)/ts; zte=(x[test]-tm)/ts
    records=[]; comparison=[]; importance=[]; histories={}; predictions=[]; weights={}
    for hidden in (2,4,8,16,32):
        for label,decay in [('constant',0.),('decay',args.decay)]:
            options=dict(hidden=hidden,eps=args.eps,delta=args.delta,max_iter=args.max_iter,decay=decay,seed=args.seed)
            full=fit_perceptron(z,y,**options)
            hold=fit_perceptron(ztr,y[train],**options)
            yp=predict(z,full['weights']); yt=predict(zte,hold['weights']); yr=predict(ztr,hold['weights'])
            fm=metrics(y,yp); trm=metrics(y[train],yr); tem=metrics(y[test],yt)
            row=[hidden,label,full['iterations'],full['converged'],full['gradient_norm'],fm['rmse'],fm['r2'],hold['iterations'],hold['converged'],hold['gradient_norm'],trm['rmse'],trm['r2'],tem['rmse'],tem['r2']]
            records.append(row); histories[(hidden,label)]=full['history']
            imp,direction=feature_importance(z,full['weights'])
            importance.extend((hidden,label,f,i,d) for f,i,d in zip(FEATURES,imp,direction))
            for j,n in enumerate(names): predictions.append((hidden,label,n,y[j],yp[j]))
            for i,w in enumerate(full['weights']): weights[f'{hidden}_{label}_{i}']=w
            print(f'{hidden:2} {label:8} iterations={full["iterations"]:5} converged={full["converged"]} R2={fm["r2"]:.5f} test_R2={tem["r2"]:.5f}',flush=True)
        models=[]
        for xx,yy in [(z,y),(ztr,y[train])]:
            model=MLPRegressor(hidden_layer_sizes=(hidden,),activation='relu',solver='lbfgs',alpha=0,max_iter=args.max_iter,tol=args.delta,random_state=args.seed,max_fun=max(15000,args.max_iter*3))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                model.fit(xx,yy)
            models.append((model,not any(issubclass(w.category,ConvergenceWarning) for w in caught)))
        full_model,ok=models[0]; hold_model,hok=models[1]
        fm=metrics(y,full_model.predict(z)); trm=metrics(y[train],hold_model.predict(ztr)); tem=metrics(y[test],hold_model.predict(zte))
        comparison.append([hidden,full_model.n_iter_,ok,fm['rmse'],fm['r2'],hold_model.n_iter_,hok,trm['rmse'],trm['r2'],tem['rmse'],tem['r2']])
    a=np.c_[np.ones(len(y)),x]; b=np.linalg.lstsq(a,y,rcond=None)[0]
    atr=np.c_[np.ones(len(train)),x[train]]; bt=np.linalg.lstsq(atr,y[train],rcond=None)[0]
    fm=metrics(y,a@b); trm=metrics(y[train],atr@bt); tem=metrics(y[test],np.c_[np.ones(len(test)),x[test]]@bt)
    write_csv(out/'models.csv',['hidden','schedule','iterations','converged','gradient_norm','full_rmse','full_r2','holdout_iterations','holdout_converged','holdout_gradient_norm','train_rmse','train_r2','test_rmse','test_r2'],records)
    write_csv(out/'sklearn.csv',['hidden','iterations','converged','full_rmse','full_r2','holdout_iterations','holdout_converged','train_rmse','train_r2','test_rmse','test_r2'],comparison)
    write_csv(out/'linear.csv',['full_rmse','full_r2','train_rmse','train_r2','test_rmse','test_r2'],[[fm['rmse'],fm['r2'],trm['rmse'],trm['r2'],tem['rmse'],tem['r2']]])
    write_csv(out/'importance.csv',['hidden','schedule','feature','mean_abs_gradient','mean_signed_gradient'],importance)
    write_csv(out/'predictions.csv',['hidden','schedule','substance','logP','predicted'],predictions)
    write_csv(out/'split.csv',['substance','split'],[(names[i],'test' if i in test else 'train') for i in range(len(y))])
    np.savez(out/'weights.npz',mean=mean,scale=scale,**weights)
    write_csv(out/'settings.csv',['parameter','value'],vars(args).items())
    for label in ('constant','decay'):
        fig,ax=plt.subplots(figsize=(7,5))
        for (h,s),history in histories.items():
            if s==label: ax.plot(history,label=f'{h} нейронов')
        ax.set(xlabel='Итерация',ylabel='MSE',yscale='log',title='Градиентный спуск: '+('постоянный шаг' if label=='constant' else 'убывающий шаг')); ax.legend(); fig.tight_layout(); fig.savefig(out/f'loss_{label}.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for label in ('constant','decay'):
        rr=[r for r in records if r[1]==label]; ax.plot([r[0] for r in rr],[r[-2] for r in rr],marker='o',label=label)
    ax.plot([r[0] for r in comparison],[r[-2] for r in comparison],marker='o',label='scikit-learn (L-BFGS)'); ax.axhline(tem['rmse'],linestyle='--',color='black',label='МНК'); ax.set(xlabel='Нейроны скрытого слоя',ylabel='RMSE на тесте',xticks=[2,4,8,16,32],title='Качество на отложенных данных'); ax.legend(); fig.tight_layout(); fig.savefig(out/'test_rmse.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6)); imp=[r for r in importance if r[0]==8 and r[1]=='constant']; imp.sort(key=lambda r:r[3]); ax.barh([r[2] for r in imp],[r[3] for r in imp]); ax.set(xlabel='Средний |d logP / dz|',title='Вклад признаков: 8 нейронов'); fig.tight_layout(); fig.savefig(out/'importance_8.png',dpi=160); plt.close(fig)


if __name__=='__main__':
    main()
