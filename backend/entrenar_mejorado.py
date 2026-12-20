"""CNN extra para la aplicación; no sustituye las 12 configuraciones de la pauta."""
import argparse, json, random
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from face_utils import preprocess

SEED=42
random.seed(SEED);np.random.seed(SEED);tf.keras.utils.set_random_seed(SEED)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--epochs',type=int,default=45)
    a=p.parse_args()
    from train import load_zip
    photos,ids,names=load_zip(a.data)
    X=[];y=[];detected=0
    for image,id_ in photos:
        crop,info=preprocess(Image.fromarray(image),require_face=False)
        detected+=int(info['faces']==1)
        X.append(np.asarray(crop,dtype=np.float32)/255.)
        y.append(ids.index(id_))
    X=np.stack(X);y=np.asarray(y)
    print(f'Rostros detectados: {detected}/{len(photos)}. Si son pocos, revisa recortes y calidad antes de confiar en la demo.')
    ii=np.arange(len(y));tr,rest=train_test_split(ii,test_size=.30,stratify=y,random_state=SEED)
    va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=SEED)
    aug=tf.keras.Sequential([
        layers.RandomFlip('horizontal'),layers.RandomRotation(.05),
        layers.RandomTranslation(.06,.06),layers.RandomZoom(.08),layers.RandomContrast(.12)
    ],name='augmentation_solo_train')
    inp=layers.Input((128,128,3));x=aug(inp)
    for filt in (32,64,96):
        x=layers.Conv2D(filt,3,padding='same',use_bias=False)(x)
        x=layers.BatchNormalization()(x);x=layers.ReLU()(x)
        x=layers.MaxPooling2D()(x)
    x=layers.GlobalAveragePooling2D()(x)
    x=layers.Dense(128,activation='relu',kernel_regularizer=regularizers.l2(1e-4))(x)
    x=layers.Dropout(.4)(x)
    model=tf.keras.Model(inp,layers.Dense(len(ids),activation='softmax')(x))
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=9,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=4,min_lr=1e-6)]
    h=model.fit(X[tr],y[tr],validation_data=(X[va],y[va]),epochs=a.epochs,batch_size=12,callbacks=callbacks,verbose=2)
    out=Path(__file__).parent/'artifacts';out.mkdir(exist_ok=True)
    model.save(out/'modelo_mejorado_128_rgb.keras')
    (out/'labels_mejorado.json').write_text(json.dumps([names[i] for i in ids],ensure_ascii=False,indent=2),encoding='utf8')
    pro=model.predict(X[te],verbose=0);pred=pro.argmax(1)
    report=classification_report(y[te],pred,labels=list(range(len(ids))),target_names=[names[i] for i in ids],output_dict=True,zero_division=0)
    (out/'mejorado_test_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'mejorado_resumen.json').write_text(json.dumps({'test_accuracy':float(accuracy_score(y[te],pred)),'test_f1_macro':float(f1_score(y[te],pred,average='macro',zero_division=0)),'train':len(tr),'val':len(va),'test':len(te),'face_detected':detected,'total':len(y)},indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for axis,key in zip(axes,['accuracy','loss']):
        axis.plot(h.history[key],label='Entrenamiento');axis.plot(h.history['val_'+key],label='Validación');axis.set_title(key);axis.legend()
    fig.tight_layout();fig.savefig(out/'mejorado_curvas.png',dpi=150);plt.close(fig)
    cm=confusion_matrix(y[te],pred,labels=list(range(len(ids))))
    fig,ax=plt.subplots(figsize=(11,9));ax.imshow(cm,cmap='Blues');ax.set_title('Modelo mejorado · Test');ax.set_xlabel('Predicción');ax.set_ylabel('Real');fig.tight_layout();fig.savefig(out/'mejorado_confusion.png',dpi=150);plt.close(fig)
    print('TEST accuracy:',report['accuracy'],'; F1 macro:',report['macro avg']['f1-score'])
    print('AVISO: este entrenamiento NO incluye datos suficientes para calibrar el rechazo de desconocidos.')
if __name__=='__main__':main()
