"""Entrena 12 arquitecturas x formatos y exporta la CNN elegida. Ejecutar: python train.py --data RUTA_ZIP"""
import argparse, csv, io, json, random, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, regularizers

SEED=42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
FORMATS=[(128,3),(128,1),(64,3),(64,1)]
KINDS=['perceptron','mlp','cnn']

def load_zip(zip_path):
    samples=[]; mapping={}
    with zipfile.ZipFile(zip_path) as z:
        csv_names=[n for n in z.namelist() if n.endswith('/sujetos.csv') or n=='sujetos.csv']
        if csv_names:
            with z.open(csv_names[0]) as f:
                for row in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                    mapping[row['id_carpeta'].strip()]=row.get('nombre_original',row['id_carpeta']).strip()
        for n in sorted(z.namelist()):
            if not n.lower().endswith(('.jpg','.jpeg','.png')) or '/images/' not in n: continue
            id_=Path(n).parent.name
            try:
                with Image.open(io.BytesIO(z.read(n))) as image:
                    image=ImageOps.exif_transpose(image).convert('RGB')
                    samples.append((np.array(image),id_))
            except Exception as e: print('Imagen omitida:',n,str(e))
    if not samples: raise RuntimeError('ZIP sin imágenes dentro de data/images/ID/')
    ids=sorted(set(y for _,y in samples))
    counts={i:sum(y==i for _,y in samples) for i in ids}
    if min(counts.values())<5: raise RuntimeError('Cada persona necesita al menos cinco imágenes para dividir train/val/test')
    print('Imágenes:',len(samples),'Clases:',len(ids),'Por clase:',counts)
    return samples,ids,{i:mapping.get(i,i) for i in ids}

def prepare(samples, indices, size, ch):
    X=[]
    for ix in indices:
        img=Image.fromarray(samples[ix][0]).convert('RGB' if ch==3 else 'L').resize((size,size),Image.Resampling.BILINEAR)
        arr=np.asarray(img,dtype=np.float32)/255.0
        if ch==1: arr=arr[...,None]
        X.append(arr)
    return np.stack(X)

def architecture(kind,size,ch,n):
    inp=layers.Input(shape=(size,size,ch))
    if kind=='perceptron':
        x=layers.Flatten()(inp)
    elif kind=='mlp':
        x=layers.Flatten()(inp)
        x=layers.Dense(128,activation='relu',kernel_regularizer=regularizers.l2(1e-4))(x)
        x=layers.Dropout(0.35)(x)
        x=layers.Dense(64,activation='relu')(x)
    else:
        x=layers.Conv2D(32,3,padding='same',activation='relu')(inp)
        x=layers.MaxPooling2D()(x)
        x=layers.Conv2D(64,3,padding='same',activation='relu')(x)
        x=layers.MaxPooling2D()(x)
        x=layers.Conv2D(128,3,padding='same',activation='relu')(x)
        x=layers.GlobalAveragePooling2D()(x)
        x=layers.Dense(64,activation='relu')(x)
        x=layers.Dropout(.35)(x)
    out=layers.Dense(n,activation='softmax')(x)
    m=tf.keras.Model(inp,out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return m

def plot_histories(histories,output):
    fig,axes=plt.subplots(4,3,figsize=(16,16))
    for ax,(key,h) in zip(axes.ravel(),histories.items()):
        for metric in ['accuracy','val_accuracy']:
            ax.plot(h[metric],label=metric)
        ax.set_title(key+' / Accuracy');ax.set_xlabel('Época');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(output/'12_accuracy.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(16,16))
    for ax,(key,h) in zip(axes.ravel(),histories.items()):
        for metric in ['loss','val_loss']: ax.plot(h[metric],label=metric)
        ax.set_title(key+' / Loss');ax.set_xlabel('Época');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(output/'12_loss.png',dpi=140);plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True,help='ZIP original con data/images/')
    parser.add_argument('--epochs',type=int,default=35)
    parser.add_argument('--out',default='artifacts')
    args=parser.parse_args(); output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
    samples,ids,names=load_zip(args.data)
    labels=np.array([ids.index(lab) for _,lab in samples]); idx=np.arange(len(labels))
    train_idx,other_idx=train_test_split(idx,test_size=.3,random_state=SEED,stratify=labels)
    val_idx,test_idx=train_test_split(other_idx,test_size=.5,random_state=SEED,stratify=labels[other_idx])
    # Misma partición para todas las arquitecturas. Test no se usa para elegir modelo.
    histories={};rows=[];best=None;best_val=-1
    for size,ch in FORMATS:
        xtr=prepare(samples,train_idx,size,ch); xval=prepare(samples,val_idx,size,ch)
        for kind in KINDS:
            tf.keras.backend.clear_session()
            key=f'{kind}_{size}x{size}x{ch}'
            m=architecture(kind,size,ch,len(ids))
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=6,restore_best_weights=True)]
            h=m.fit(xtr,labels[train_idx],validation_data=(xval,labels[val_idx]),epochs=args.epochs,batch_size=16,callbacks=callbacks,verbose=2)
            histories[key]=h.history
            probs=m.predict(xval,verbose=0); pred=probs.argmax(1)
            row={'modelo':key,'val_accuracy':float(accuracy_score(labels[val_idx],pred)), 'val_f1_macro':float(f1_score(labels[val_idx],pred,average='macro',zero_division=0)),'val_loss':float(m.evaluate(xval,labels[val_idx],verbose=0)[0])}
            rows.append(row)
            # Para APK exige RGB 128 y CNN. Las 12 sirven para investigación; elegir el mejor general por validación separadamente.
            if kind=='cnn' and size==128 and ch==3:
                m.save(output/'modelo_128_rgb.keras')
            if row['val_f1_macro']>best_val:
                best_val=row['val_f1_macro'];best=key
            print('RESULTADO',row)
    with (output/'comparacion_12.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    plot_histories(histories,output)
    (output/'labels.json').write_text(json.dumps([names[i] for i in ids],ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'metadata.json').write_text(json.dumps({'best_validation_model':best,'deployment_model':'cnn_128x128x3','seed':SEED,'train_images':len(train_idx),'val_images':len(val_idx),'test_images':len(test_idx)},indent=2),encoding='utf-8')
    model=tf.keras.models.load_model(output/'modelo_128_rgb.keras')
    xtest=prepare(samples,test_idx,128,3);probs=model.predict(xtest,verbose=0);pred=probs.argmax(1)
    report=classification_report(labels[test_idx],pred,labels=list(range(len(ids))),target_names=[names[i] for i in ids],output_dict=True,zero_division=0)
    (output/'test_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    cm=confusion_matrix(labels[test_idx],pred,labels=list(range(len(ids))))
    fig,ax=plt.subplots(figsize=(12,10));ax.imshow(cm,cmap='Blues');ax.set_xlabel('Predicción');ax.set_ylabel('Real');ax.set_title('Test - CNN 128 RGB');fig.tight_layout();fig.savefig(output/'matriz_confusion_test.png',dpi=150);plt.close(fig)
    # Mosaico de aciertos/errores, sin compartirlo públicamente
    chosen=list(range(min(12,len(test_idx))));fig,axes=plt.subplots(3,4,figsize=(12,10))
    for ax,k in zip(axes.ravel(),chosen):
        ax.imshow(samples[test_idx[k]][0]);ax.set_title(('OK' if pred[k]==labels[test_idx[k]] else 'ERROR')+f'\nReal:{names[ids[labels[test_idx[k]]]]}\nPred:{names[ids[pred[k]]]}',fontsize=8);ax.axis('off')
    fig.tight_layout();fig.savefig(output/'muestras_test_privadas.png',dpi=100);plt.close(fig)
    print('Mejor validación:',best,'; exportación CNN 128RGB. Test:',report['accuracy'])
    print('ATENCIÓN: el rechazo de desconocidos aún requiere fotos de personas NO inscritas para calibración.')
if __name__=='__main__':main()
