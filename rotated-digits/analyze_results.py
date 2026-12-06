"""Create figures and exact comparison tables from measured results only."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from peft.data import prepare

ROOT = Path(__file__).resolve().parent
NAMES = {'source_only':'Source-only', 'full':'Full fine-tuning', 'adapter':'Adapter-only'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'results'/'main')
    args = parser.parse_args()
    result = json.loads((args.run/'results.json').read_text())
    protocol = json.loads((args.run/'protocol.json').read_text())
    data, manifest = prepare(ROOT/'data',protocol['config'])
    figures = args.run/'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    rows = []
    for name,r in result['conditions'].items():
        count,train = r['parameters'],r['training']
        rows.append({'condition':name,'target_accuracy_percent':100*r['target_test']['accuracy'],
                     'target_macro_f1':r['target_test']['macro_f1'],
                     'target_validation_accuracy_percent':100*r['target_validation']['accuracy'],
                     'total_parameters':count['total'],'target_trainable_parameters':count['trainable'],
                     'target_trainable_percent':100*count['trainable']/count['total'],
                     'adaptation_seconds':train['seconds'] if train else '',
                     'epochs_completed':train['epochs_completed'] if train else 0,
                     'selected_epoch':train['selected_epoch'] if train else ''})
    with (args.run/'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    fig,axes = plt.subplots(2,10,figsize=(10.5,2.7))
    x,y = data['source']['train']; xt,_ = data['target']['train']
    for digit in range(10):
        index = np.flatnonzero(y.numpy()==digit)[0]
        for row,images in enumerate([x,xt]):
            axes[row,digit].imshow(images[index].reshape(8,8),cmap='gray_r',vmin=0,vmax=1)
            axes[row,digit].set_xticks([]);axes[row,digit].set_yticks([])
        axes[0,digit].set_title(str(digit))
    axes[0,0].set_ylabel('Original'); axes[1,0].set_ylabel('15° rotation')
    fig.tight_layout();fig.savefig(figures/'domain_shift.png',bbox_inches='tight');plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,4.6))
    vmax = max(max(map(max,result['conditions'][name]['target_test']['confusion_matrix'])) for name in ['full','adapter'])
    for ax,name in zip(axes,['full','adapter']):
        matrix = np.array(result['conditions'][name]['target_test']['confusion_matrix'])
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=vmax)
        for i in range(10):
            for j in range(10):
                ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=7,
                        color='white' if matrix[i,j]>vmax/2 else '#13243d')
        ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted digit',ylabel='True digit',title=NAMES[name])
    fig.tight_layout();fig.savefig(figures/'confusion_matrices.png',bbox_inches='tight');plt.close(fig)
    errors = {}
    fig,axes = plt.subplots(2,6,figsize=(10.5,3.8))
    for row,name in enumerate(['full','adapter']):
        metrics = result['conditions'][name]['target_test']
        pred,y = np.array(metrics['predictions']),np.array(metrics['labels'])
        bad = np.flatnonzero(pred!=y)
        errors[name] = {'error_count':len(bad),'first_six_error_indices':bad[:6].tolist()}
        matrix = np.array(metrics['confusion_matrix'])
        pairs = sorted([(int(matrix[i,j]),i,j) for i in range(10) for j in range(10) if i!=j],reverse=True)
        errors[name]['common_confusions'] = [{'count':n,'true':i,'predicted':j} for n,i,j in pairs[:5]]
        for col,ax in enumerate(axes[row]):
            ax.axis('off')
            if col<len(bad):
                k=bad[col];ax.imshow(data['target']['test'][0][k].reshape(8,8),cmap='gray_r',vmin=0,vmax=1)
                ax.set_title(f'True {y[k]} / predicted {pred[k]}',fontsize=8)
        axes[row,0].text(-0.25,0.5,NAMES[name],rotation=90,va='center',ha='center',transform=axes[row,0].transAxes,fontsize=10)
    fig.tight_layout();fig.savefig(figures/'errors.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5))
    for name,color in [('full','#315da8'),('adapter','#b16825')]:
        h=result['conditions'][name]['training']['history']
        ax.plot([v['epoch'] for v in h],[100*v['validation_accuracy'] for v in h],label=NAMES[name],color=color)
    ax.set(xlabel='Target training epoch',ylabel='Validation accuracy (%)',ylim=(0,100));ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(figures/'learning_curves.png',bbox_inches='tight');plt.close(fig)
    summary = {'rows':rows,'errors':errors,'source_test_accuracy_percent':100*result['source_test']['accuracy'],
               'parameter_reduction_percent':result['parameter_reduction_percent'],
               'accuracy_gap_pp':100*(result['conditions']['full']['target_test']['accuracy']-result['conditions']['adapter']['target_test']['accuracy']),
               'split_counts':{k:sum(v) for k,v in manifest['class_counts'].items()}}
    (args.run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
