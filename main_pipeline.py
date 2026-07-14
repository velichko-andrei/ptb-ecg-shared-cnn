import os
from datetime import datetime
import json
import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import precision_recall_fscore_support
from tensorflow.keras.regularizers import l2
from tensorflow.keras import layers, models, callbacks, Input, backend as K
from sklearn.decomposition import TruncatedSVD 
from keras import layers, models, callbacks
import heartpy as hp
import keras
import pywt
import pickle
from tensorflow.keras import backend as K
from sklearn.utils import class_weight
import gc

import ENTRMAP as EM


# Использовать float16 для вычислений (для NVIDIA)
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# сохранение результатов
results_dir = f"ECG_Research/Research_{datetime.now().strftime('%Y%m%d_%H%M')}"
os.makedirs(results_dir, exist_ok=True)


LEADS = [1, 6, 10] # leads ECG   0='Lead I', 1='Lead II' 6='V2', 10 = 'V5'
DATASET_PATH = "ptb-diagnostic-ecg-database-1.0.0"
CLASS_NAMES = ['healthy control', 'myocardial infarction', 'cardiomyopathy', 'heart failure', 
               'bundle branch block', 'dysrhythmia', 'hypertrophy', 
               'valvular heart disease', 'myocarditis', 'n/a'] # названия классов

def Continuous_wavelet(signal):
    wavelet_form = 'morl'  # Тип непрерывных вейвлетов
    scale_range = (1, 128)
    scales = np.linspace(scale_range[0], scale_range[1], num=128)
    coefs, _ = pywt.cwt(signal, scales=scales, wavelet=wavelet_form, sampling_period=0.001)
    return coefs

def read_and_label_records(base_path):
    data,labels, DT, all_records = [], [], [], []
    count_lab = [0]*len(CLASS_NAMES) # инициализация счетчиков классов
    for patient in os.listdir(base_path):
        patient_path = os.path.join(base_path, patient)
        if not os.path.isdir(patient_path): continue
        for record in os.listdir(patient_path):
            if record.endswith('.hea'):
                all_records.append(os.path.join(patient_path, record[:-4]))
    for record_path in tqdm(all_records, desc="Reading ECG Records"):
        try:
            rec = wfdb.rdrecord(record_path, sampfrom=0, sampto=15000)  
            sig = rec.p_signal[:, LEADS]  # leads ECG                       
            diagnosis_text = " ".join(rec.comments)
            start = diagnosis_text.find('Reason for admission: ') + 22
            end = diagnosis_text.find('Acute infarction') -1
            dt = diagnosis_text[start:end]
            DT.append(dt) 
            for c in range(len(CLASS_NAMES)):
                if CLASS_NAMES[c] in dt.lower():
                   label = c
                   count_lab[c] +=1  # счетчик каждого класса
            data.append(sig)
            labels.append(label)
            
        except Exception as e:
            print(f"Skipping {record_path} due to error: {e}")
    print(f"Loaded {len(data)} ECG samples")
    data = np.array(data)
    labels = np.array(labels)
    
    for c in range(len(CLASS_NAMES)):
        print(f"{c} " + CLASS_NAMES[c] + f": {count_lab[c]}")
    print(f"Итого распознаных диагнозов: {sum(count_lab)}") 
    
    return data, labels, DT

def plot_1_lead(sample, title, peaks):
    frame_length = sample.shape[0]
    time = np.arange(frame_length)
    plt.plot(time, sample)
    plt.title(title + " (few leads)")
    plt.xlim([0, frame_length])
    plt.grid(True)
    plt.tight_layout()
    for index in peaks:
        plt.axvline(x=index, color='gray')
    plt.show()

def remove_baseline(sig, fs=1000, method='lowpass'):  # Фильтрация
    if method == 'lowpass':
        b, a = butter(1, 0.5 / (fs / 2), btype='high')
        filtered = filtfilt(b, a, sig, axis=0)
    elif method == 'average':
        kernel_size = int(fs * 0.2)  # 200 ms
        kernel = np.ones(kernel_size) / kernel_size
        avg = np.apply_along_axis(lambda x: np.convolve(x, kernel, mode='same'), axis=0, arr=sig)
        filtered = sig - avg
    return filtered

def lowpass_filter(sig, cutoff=50, fs=1000, order=3):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    # Применяем фильтр по оси 0 (время)
    filtered = filtfilt(b, a, sig, axis=0)
    return filtered

def get_sharp_qrs_final(lead2, fs=1000):
    # Полосовой фильтр (Bandpass) 20-40 Гц нижняя границца отсекает подъем ST
    low = 20 / (0.5 * fs)
    high = 40 / (0.5 * fs)
    b, a = butter(2, [low, high], btype='band')
    filtered = filtfilt(b, a, lead2)   
    # Вторая производная (ускорение), находит "острые углы" сигнала, игнорируя амплитуду
    acceleration = np.diff(filtered, n=2)**2    
    # Сглаживание коротким окном (чтобы не размазать точность)
    window = int(0.01 * fs) # 10 мс
    smoothed = np.convolve(acceleration, np.ones(window)/window, mode='same')    
    peaks, _ = find_peaks(smoothed, distance=int(0.5 * fs), prominence=np.percentile(smoothed, 95) * 0.5)    
    # Коррекция смещения из-за np.diff (n=2 укорачивает массив на 2)
    return peaks + 1

    
def get_peaks_svd_entropy(sig_multichannel, fs=1000, debug=False, record_idx=0):
    # Нормализуем каждое отведение по его собственной энергии
    sig_std = sig_multichannel / (np.std(sig_multichannel, axis=0) + 1e-6)
    
    # 1. Вычисляем производную (High-pass эффект) - убирает медленные подъемы ST и оставляет резкие движения
    diff_sig = np.diff(sig_std, axis=0)
    
    # 2. Применяем SVD для выделения главной компоненты (Coherent Energy)
    svd = TruncatedSVD(n_components=1)
    main_component = svd.fit_transform(diff_sig).flatten()
    
    # 3. Вычисляем мгновенную энергию (квадрат компоненты)
    energy = main_component**2
    
    # 4. Сглаживание для формирования четкого купола пика
    window = int(0.02 * fs) # 20 мс
    smoothed = np.convolve(energy, np.ones(window)/window, mode='same')
    
    # 5. Поиск пиков по адаптивному порогу
    thresh = np.percentile(smoothed, 95) * 0.5
    peaks, _ = find_peaks(smoothed, distance=int(0.5 * fs), height=thresh)
    
    return peaks + 1 # коррекция diff


def CWT_calculate(x_data, y_data):
    x_data_new, x_data_CWT, x_data_SVD, y_data_new = [], [], [], [] 
    for i in range(x_data.shape[0]):
        if (y_data[i] < 2):
            # Фильтруем каждое отведение отдельно
            signal = remove_baseline(x_data[i], fs=1000, method='average')
            signal = lowpass_filter(signal, cutoff=50, fs=1000, order=3)
            # Список для вейвлетов всех рассчитанных каналов
            multi_lead_cwt = []
            multi_lead_svd = []
            
            for lead in range(len(LEADS)):
                cwt = Continuous_wavelet(signal[:, lead])
                cwt = np.abs(cwt).astype(np.float16)  # конвертируем в float16
                svd = EM.get_2d_map_entropy(EM.SVD,cwt,(10,10)).astype(np.float16)  # Энтропия вейвлета > 1 мин/сигнал!
                multi_lead_cwt.append(cwt)
                multi_lead_svd.append(svd)
            
            # Склеиваем в тензор (128, 15000, L)
            multi_lead_cwt = np.stack(multi_lead_cwt, axis=-1)
            multi_lead_svd = np.stack(multi_lead_svd, axis=-1)
            
            myocard = [1, 0] if y_data[i] == 1 else [0, 1]
            x_data_new.append(signal.astype(np.float16)) 
            x_data_CWT.append(multi_lead_cwt)
            x_data_SVD.append(multi_lead_svd)
            y_data_new.append(myocard)
            print(f'\r CWT calculate from Base : {i+1}/{x_data.shape[0]} ', end='')
            
    return np.array(x_data_new), np.array(x_data_CWT), np.array(x_data_SVD), np.array(y_data_new)   # Преобразование из списков в массивы        

def group_segment(x_data, CWT, SVD, y_data):
    x_data_sliced, CWT_sliced, SVD_sliced, y_data_new, groups = [], [], [], [], []  # нарезанные сигналы, вейвлеты, диагнозы, метки групп
    for i in range(x_data.shape[0]):
        # Ищем пики по 2-му отведению (Lead II)
        signal_for_peaks = x_data[i][:, 0] 
        peaks = get_peaks_svd_entropy(x_data[i], fs=1000) # SVD поиск
        
        if len(peaks) > 2:  peaks = peaks[1:-1]  # обрезаем первый и последний
        limit = 10 if (y_data[i,0] == 1) else 25 # Для больных берем меньше ударов для балланса базы

        N = 400
        for peak in peaks[:limit]:      # peaks

            if peak - N >= 0 and peak + N <= x_data[i].shape[0]:
                sub_signal = x_data[i][peak - N:peak + N, :] # (1000, LEADS)
                sub_CWT = CWT[i, :, peak - N:peak + N, :]    # (128, 1000, LEADS)
                sub_SVD = SVD[i, :, peak - N:peak + N, :]    # (128, 1000, LEADS)
                x_data_sliced.append(sub_signal)
                CWT_sliced.append(sub_CWT)
                SVD_sliced.append(sub_SVD)
                y_data_new.append(y_data[i])
                groups.append(i)
                
        print(f'\r CWT slicing : {i + 1}/{x_data.shape[0]}', end='')
        
    # Конвертация в массивы и сокращение размерности
    x_data_sliced = np.array(x_data_sliced, dtype=np.float16)
    CWT_sliced = np.array(CWT_sliced, dtype=np.float16)
    SVD_sliced = np.array(SVD_sliced, dtype=np.float16)
    y_data_new = np.array(y_data_new, dtype=np.int8) # Метки лучше в int8
    groups = np.array(groups, dtype=np.int32)
    
    return x_data_sliced, CWT_sliced, SVD_sliced, y_data_new, groups

# SHARED ENCODER - обработка каждого канала отдельно, но общими весами 
def create_shared_encoder(input_shape):
    encoder_input = Input(shape=input_shape)
    
    # Блок 1
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(0.0001))(encoder_input)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Блок 2
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(0.0001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Блок 3
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2(0.0001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    # Вместо Flatten используем GlobalAveragePooling
    x = layers.GlobalAveragePooling2D()(x)
    
    return models.Model(encoder_input, x, name="shared_encoder")

# Конкатенация признаков каналов и линейный классификатор
def build_shared_weights_model(shape_per_lead, num_leads):
    shared_encoder = create_shared_encoder(shape_per_lead)
    
    inputs = []
    features = []
    
    for i in range(num_leads):
        lead_input = Input(shape=shape_per_lead, name=f"lead_{i}")
        lead_out = shared_encoder(lead_input)
        inputs.append(lead_input)
        features.append(lead_out)
    
    # Объединяем признаки от всех отведений
    merged = layers.Concatenate()(features)
    
    # Полносвязный классификатор
    x = layers.Dense(128, activation='relu', kernel_regularizer=l2(0.0001))(merged)
    x = layers.Dropout(0.4)(x) # Чуть увеличим дропаут для стабильности
    x = layers.Dense(32, activation='relu')(x)
    output = layers.Dense(2, activation='softmax')(x)
    
    return models.Model(inputs=inputs, outputs=output)


# БАЗА 
if (1):   # 1- читать из бинарного файла, 0 - считать из базы и записать в файл
    print('SVD file loading...')
    with open('SVD_matrix_1_6_10.pkl', 'rb') as f: 
        x_data, x_data_CWT, x_data_SVD, y_data  = matrix = pickle.load(f)
else:
    raw_data, labels, DT = read_and_label_records(DATASET_PATH)
    matrix = x_data, x_data_CWT, x_data_SVD, y_data = CWT_calculate(raw_data, labels)  
    with open('SVD_matrix_1_6_10_copy.pkl', 'wb') as f:
        print('SVD file writing..')
        pickle.dump(matrix, f)
sub_x_data, sub_x_data_CWT, sub_x_data_SVD, sub_y_data, groups = group_segment(x_data, x_data_CWT, x_data_SVD, y_data) 

# изменение масштаба 
# sub_x_data_SVD = sub_x_data_SVD[:,1:32,:,:]

# --- 1. ПРЕДОБРАБОТКА ДАННЫХ (Нормализация тензора) ---
print(" Preprocessing data...")
# Применяем логарифмирование для сжатия динамического диапазона (зубцы P/T станут виднее)
x_data_norm = np.log1p(np.abs(sub_x_data_CWT.astype(np.float32)))  # или SVD / CWT
# Z-score нормализация (центрирование данных)
mean = np.mean(x_data_norm)
std = np.std(x_data_norm)
x_data_norm = ((x_data_norm - mean)/(std + 1e-6)).astype (np.float16)
y_data = sub_y_data



# визуальное отображение
scale_range = (1, 128)
for i in  range(0,10,5):   # sub_x_data.shape[0]
  plot_1_lead(sub_x_data[i], f"Sample {i}" + f" {CLASS_NAMES[sub_y_data[i,0]]}", [400])
'''
  for j in range (len(LEADS)):  
      sub_x = sub_x_data [i, :, j]
      coef = sub_x_data_CWT[i, :, :, j] # каждое отведение
           
      # Визуализация вейвлет-коэффициентов
      plt.imshow(np.abs(coef), extent=[0, len(sub_x), scale_range[1], scale_range[0]], cmap='jet', aspect='auto', vmax=np.percentile(np.abs(coef), 99))
      plt.colorbar(label='Magnitude')
      plt.ylabel('Scale')
      plt.xlabel('Time')
      plt.title(f'Continuous Wavelet {i}')
      plt.show()
'''

# --- 2. ГРУППОВОЙ K-FOLD И ЦИКЛ ОБУЧЕНИЯ ---
gkf = GroupKFold(n_splits=5)
results_data = [] # метрики для таблицы
accuracy_scores = []
histories = []
best_acc = 0.0

print(" GroupKFold processing...")

for fold, (train_index, test_index) in enumerate(gkf.split(x_data_norm, y_data, groups)):
    print(f"\n{'='*20} FOLD {fold+1} {'='*20}")
    
    # Подготовка данных
    x_train_raw, x_test_raw = x_data_norm[train_index], x_data_norm[test_index]
    y_train, y_test = y_data[train_index], y_data[test_index]
    
    # Разделяем каналы на список массивов для Functional API (без него работает)
    num_leads = x_train_raw.shape[3]
    x_train_list = [x_train_raw[:, :, :, i:i+1] for i in range(num_leads)]
    x_test_list = [x_test_raw[:, :, :, i:i+1] for i in range(num_leads)]

    K.clear_session()
    gc.collect()

    # Сборка модели
    shape_per_lead = (x_train_raw.shape[1], x_train_raw.shape[2], 1)
    model = build_shared_weights_model(shape_per_lead, num_leads)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-5), # Стартовая скорость обучения (можно поменьше)
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1), # Добавляем сглаживание
        metrics=['accuracy']
    )

    # Управление обучением
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)

    # Веса классов
    cw_dict = {0: 1.0, 1: 2.0} 
    
    history = model.fit(
        x_train_list, y_train, # Подаем список массивов
        class_weight=cw_dict,
        validation_data=(x_test_list, y_test),
        batch_size=32, # Увеличили до 32 для стабильности BatchNorm
        epochs=150,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )

   

    # 6. ОЦЕНКА РЕЗУЛЬТАТОВ (Сегменты + Пациенты)
    y_pred = model.predict(x_test_list)
    y_test_labels = np.argmax(y_test, axis=1)
    y_pred_labels = np.argmax(y_pred, axis=1)
    
    # Блок оценки по пациентам (Голосование)
    test_groups = groups[test_index]
    unique_patients = np.unique(test_groups)
    pat_y_true, pat_y_pred = [], []

    for p_id in unique_patients:
        p_idx = np.where(test_groups == p_id)[0]
        pat_y_true.append(y_test_labels[p_idx[0]]) # Истинный диагноз пациента
        # Усредняем вероятности всех сегментов пациента
        avg_prob = np.mean(y_pred[p_idx], axis=0)
        pat_y_pred.append(np.argmax(avg_prob))

    # Метрики по сегментам (для таблицы)
    p_seg, r_seg, f1_seg, _ = precision_recall_fscore_support(y_test_labels, y_pred_labels, average=None)
    acc_seg = accuracy_score(y_test_labels, y_pred_labels)
    
    # Метрики по пациентам
    acc_pat = accuracy_score(pat_y_true, pat_y_pred)
    p_pat, r_pat, f1_pat, _ = precision_recall_fscore_support(pat_y_true, pat_y_pred, average=None)

    # Сохранение лучшей модели (теперь по точности пациентов, это важнее)
    if acc_pat > best_acc:
        best_acc = acc_pat
        model.save(f"{results_dir}/BEST_MODEL_overall.h5")
        print(f"--- New overall best model saved (Patient Acc: {acc_pat:.4f}) ---")
    
    # Сохраняем в таблицу (добавляем колонки Patient_Acc)
    results_data.append({
        'Fold': fold + 1,
        'Seg_Acc': acc_seg,
        'Pat_Acc': acc_pat,
        'Inf_F1_Pat': f1_pat[0],
        'Hlt_F1_Pat': f1_pat[1],
        'Inf_Recall_Pat': r_pat[0],
        'Hlt_Recall_Pat': r_pat[1]
    })
    
    accuracy_scores.append(acc_pat)
    histories.append(history.history)
    
    print(f"\nFold {fold+1} Patient-Level Accuracy: {acc_pat:.4f}")
    print(classification_report(pat_y_true, pat_y_pred, target_names=['Infarction', 'Healthy']))

# 7. ФИНАЛЬНАЯ ТАБЛИЦА И СТАТИСТИКА 
print(f"\n{'='*20} PATIENT-LEVEL SUMMARY TABLE {'='*20}")
df_results = pd.DataFrame(results_data)

# Расчет AVERAGE и STD
numeric_cols = df_results.select_dtypes(include=[np.number]).columns
mean_vals = df_results[numeric_cols].mean()
std_vals = df_results[numeric_cols].std()

mean_row = mean_vals.to_dict(); mean_row['Fold'] = 'AVERAGE'
std_row = std_vals.to_dict(); std_row['Fold'] = 'STD'

df_results = pd.concat([df_results, pd.DataFrame([mean_row, std_row])], ignore_index=True)
pd.options.display.float_format = '{:,.4f}'.format
print(df_results.to_string(index=False))

# Сохранение результатов
df_results.to_csv(f"{results_dir}/final_patient_metrics.csv", index=False)

# Экспорт историй обучения
serializable_hist = [{k: [float(v) for v in vals] for k, vals in h.items()} for h in histories]
with open(f"{results_dir}/learning_histories.json", "w") as f:
    json.dump(serializable_hist, f)

# 8. ГРАФИКИ (DPI 300 для публикации)
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
for i, hist in enumerate(histories):
    plt.plot(hist['accuracy'], '--', alpha=0.4, label=f'Train F{i+1}')
    plt.plot(hist['val_accuracy'], '-', linewidth=2, label=f'Val F{i+1}')
plt.title('Accuracy Evolution (Segment-level)')
plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend(ncol=2); plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
for i, hist in enumerate(histories):
    plt.plot(hist['loss'], '--', alpha=0.4, label=f'Train F{i+1}')
    plt.plot(hist['val_loss'], '-', linewidth=2, label=f'Val F{i+1}')
plt.title('Loss Evolution (Categorical Crossentropy)')
plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(ncol=2); plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{results_dir}/final_plots.png", dpi=300)
plt.show()

