#!/usr/bin/env python3
"""Prediksi harga kos sekitar Universitas Brawijaya."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

_parser = argparse.ArgumentParser(description='Proyek akhir prediksi harga kos UB, 5-fold GroupKFold')
_parser.add_argument('--dataset', '--csv', dest='dataset', type=Path,
                     help='Lokasi dataset (.csv atau .xlsx)')
_parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'hasil',
                     help='Folder keluaran evaluasi dan grafik')
_parser.add_argument('--cek-data-saja', action='store_true',
                     help='Hanya periksa data, kelompok, dan pembagian, tanpa melatih model')
_args = _parser.parse_args()
if _args.dataset is None:
    folder = Path(__file__).resolve().parent
    kandidat_file = sorted(p for p in folder.iterdir()
                           if p.is_file() and p.suffix.lower() in {'.csv', '.xlsx'}
                           and not p.name.startswith('~$'))
    if len(kandidat_file) != 1:
        _parser.error('Letakkan satu dataset CSV/XLSX di folder kode atau tentukan --dataset.')
    DATASET_PATH = kandidat_file[0]
else:
    DATASET_PATH = _args.dataset.resolve()
if not DATASET_PATH.is_file():
    _parser.error(f'File dataset tidak ditemukan: {DATASET_PATH}')
if DATASET_PATH.suffix.lower() not in {'.csv', '.xlsx'}:
    _parser.error('Format dataset harus .csv atau .xlsx.')
OUTPUT_DIR = _args.output.resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Konfigurasi dan library

import os
import re
import json
import hashlib
import time
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path
from itertools import combinations
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone, BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, ParameterGrid
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

# Kompatibilitas CatBoost dengan scikit-learn.
if not hasattr(CatBoostRegressor, '__sklearn_tags__'):
    CatBoostRegressor.__sklearn_tags__ = BaseEstimator.__sklearn_tags__
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

SEED = 42
PROPORSI_UJI_KELOMPOK = 0.20
JUMLAH_FOLD = 5
BATAS_HARGA_MAHAL = 2_000_000
TARGET = 'price_per_month'
# Batas harga untuk analisis per rentang.
BINS_HARGA = [0, 1_000_000, 1_500_000, 2_000_000, np.inf]
LABEL_HARGA = ['< Rp1 juta', 'Rp1 juta – < Rp1,5 juta',
               'Rp1,5 juta – < Rp2 juta', '≥ Rp2 juta']


def display(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        with pd.option_context('display.max_rows', 50, 'display.max_columns', 32,
                               'display.width', 180, 'display.max_colwidth', 70):
            print(obj.to_string())
    else:
        print(obj)
    print()


def simpan_grafik(nama):
    tujuan = OUTPUT_DIR / nama
    plt.savefig(tujuan, dpi=160, bbox_inches='tight')
    plt.close()
    print('Grafik disimpan:', tujuan.name)


pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 65)
sns.set_theme(style='whitegrid')

versi_library = {nama: (sys.modules['xgboost'].__version__ if nama == 'xgboost' else version(nama)) for nama in
                 ['numpy', 'pandas', 'scikit-learn', 'catboost', 'lightgbm', 'xgboost', 'matplotlib']}
display(pd.Series(versi_library, name='versi').to_frame())


# Membaca dan memeriksa dataset

if DATASET_PATH.suffix.lower() == '.xlsx':
    data_asli = pd.read_excel(DATASET_PATH, dtype='string', engine='openpyxl')
else:
    data_asli = pd.read_csv(DATASET_PATH, dtype='string', encoding='utf-8-sig', sep=None, engine='python')
hash_sumber = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
data = data_asli.copy().reset_index(drop=True)
if len(data) != 205:
    raise ValueError(f'Dataset final diharapkan 205 baris, ditemukan {len(data)} baris. Periksa versi dataset.')
print('File sumber', DATASET_PATH.name)
print('Ukuran data', data.shape)
print('SHA-256', hash_sumber)
display(data.head())


# Membaca dan memeriksa dataset

audit_awal = pd.DataFrame({
    'tipe_data': data.dtypes.astype(str),
    'jumlah_kosong': data.isna().sum(),
    'persen_kosong': (100 * data.isna().mean()).round(2),
    'nilai_unik': data.nunique()
})
display(audit_awal)
print('Duplikat seluruh kolom', int(data.duplicated().sum()))


# Validasi dan pengolahan fitur

JARAK_UB = 'distance_to_UB (km)'
FURNITUR = {
    'table_quality': 'table_available',
    'chair_quality': 'chair_available',
    'wardrobe_quality': 'wardrobe_available',
    'bed_quality': 'bed_available'
}
NUMERIK = [JARAK_UB] + ['room_size', 'min_periode']
BINER = {
    'common_area': 'Ruang bersama', 'kitchen': 'Dapur',
    'air_conditioner': 'AC', 'electricity_included': 'Listrik termasuk sewa',
    'shower (0/1)': 'Shower', 'water_heater (0/1)': 'Water heater',
    'water_dispenser (0/1)': 'Dispenser', 'cleaning_service (0/1)': 'Layanan kebersihan',
    'table_available': 'Meja', 'chair_available': 'Kursi',
    'wardrobe_available': 'Lemari', 'bed_available': 'Kasur'
}

BINER_ASLI = [k for k in BINER if k not in FURNITUR.values()]
BINER.update({'closet_type (0/1)': 'Jenis kloset (1 = duduk)',
              'bathroom_kode_2': 'Kamar mandi (1 = kode sumber 2)'})
KATEGORI_LAIN = {'type': 'Tipe kos', 'parking': 'Parkir',
                 'fridge (0/1/2)': 'Kulkas', 'television (0/1/2)': 'Televisi'}
DOMAIN = {'type': ['Campur', 'Putra', 'Putri'], 'parking': [0, 1, 2],
          'fridge (0/1/2)': [0, 1, 2], 'television (0/1/2)': [0, 1, 2]}
kode_sumber = {k: [0, 1] for k in BINER_ASLI + ['closet_type (0/1)']}
kode_sumber.update({k: [0, 1, 2, 3] for k in FURNITUR})
kode_sumber.update({'bathroom': [1, 2], **DOMAIN})
wajib_lengkap = NUMERIK + [TARGET] + list(kode_sumber)
kurang = sorted(set(wajib_lengkap + ['address', 'latitude_longitude', 'name']) - set(data))
if kurang:
    raise ValueError(f'Kolom yang belum ditemukan pada dataset: {kurang}')

PENANDA_KOSONG = {'', '-', '--', '–', '—', '?', 'na', 'n/a', 'nan', 'none', 'null',
                  'unknown', 'tidak diketahui', 'belum diketahui', 'tidak tahu',
                  'tidak diisi', 'tidak tercantum', 'tidak ada informasi'}
alasan = pd.DataFrame('', index=data.index, columns=wajib_lengkap)
for kolom in wajib_lengkap:
    teks = data_asli[kolom].astype('string').str.strip()
    kosong = teks.isna() | teks.str.casefold().isin(PENANDA_KOSONG)
    if kolom == 'type':
        nilai = teks.str.title()
    else:
        nilai = pd.to_numeric(teks.str.replace(',', '.', regex=False), errors='coerce').astype(float)
    if kolom in kode_sumber:
        valid = nilai.isin(kode_sumber[kolom])
    elif kolom == JARAK_UB:
        valid = np.isfinite(nilai) & nilai.ge(0)
    else:
        valid = np.isfinite(nilai) & nilai.gt(0)
    alasan.loc[kosong, kolom] = 'kosong/tidak diketahui'
    alasan.loc[~kosong & ~valid, kolom] = 'nilai di luar definisi'
    data[kolom] = nilai.where(valid & ~kosong)

for lama, baru in FURNITUR.items():
    data[baru] = data[lama].map({0: 0, 1: 1, 2: 1, 3: 1})
data['bathroom_kode_2'] = data['bathroom'].map({1: 0, 2: 1})

lengkap = alasan.eq('').all(axis=1)
audit_fitur = pd.DataFrame({
    'kosong_atau_tidak_diketahui': alasan.eq('kosong/tidak diketahui').sum(),
    'di_luar_definisi': alasan.eq('nilai di luar definisi').sum()
})
display(audit_fitur)
audit_baris = data_asli.loc[~lengkap, ['name']].copy()
audit_baris.insert(0, 'baris_data', audit_baris.index + 1)
audit_baris['alasan_penghapusan'] = [
    ' | '.join(f'{k} = {data_asli.at[i, k]!r} ({sebab})'
               for k, sebab in alasan.loc[i].items() if sebab)
    for i in audit_baris.index]
with pd.option_context('display.max_colwidth', None, 'display.max_rows', None):
    display(audit_baris)
print(f'Data valid: {int(lengkap.sum())}/{len(data)} listing')
if not lengkap.all():
    raise ValueError('Dataset memiliki nilai kosong atau tidak valid. Periksa tabel audit.')
display(data.loc[lengkap, list(FURNITUR) + list(FURNITUR.values())].head())
display(pd.DataFrame({'kode_0': data.loc[lengkap, list(BINER)].eq(0).sum(),
                      'kode_1': data.loc[lengkap, list(BINER)].eq(1).sum()}))


# Pengelompokan berdasarkan alamat dan koordinat

KOSONG_IDENTITAS = PENANDA_KOSONG

def kunci_alamat(nilai):
    if pd.isna(nilai):
        return None
    teks = unicodedata.normalize('NFKC', str(nilai)).casefold().strip()
    if teks in KOSONG_IDENTITAS:
        return None
    teks = re.sub(r'[^\w\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks or None

def kunci_koordinat(nilai):
    if pd.isna(nilai) or str(nilai).strip().casefold() in KOSONG_IDENTITAS:
        return None
    teks = str(nilai).strip().strip('()[] ')
    bagian = teks.split(',')
    if len(bagian) != 2:
        raise ValueError(f'Format koordinat perlu diperiksa {nilai!r}')
    try:
        lintang, bujur = [Decimal(b.strip()) for b in bagian]
    except InvalidOperation as masalah:
        raise ValueError(f'Koordinat perlu diperiksa {nilai!r}') from masalah
    if not lintang.is_finite() or not bujur.is_finite():
        raise ValueError(f'Koordinat harus berupa angka hingga {nilai!r}')
    if not (-90 <= lintang <= 90 and -180 <= bujur <= 180):
        raise ValueError(f'Koordinat di luar jangkauan {nilai!r}')
    angka = [Decimal(0) if v == 0 else v.normalize() for v in [lintang, bujur]]
    return ','.join(format(v, 'f') for v in angka)

def bentuk_kelompok(alamat, koordinat):
    induk = list(range(len(alamat)))

    def akar(i):
        while induk[i] != i:
            induk[i] = induk[induk[i]]
            i = induk[i]
        return i

    for kumpulan_kunci in [alamat, koordinat]:
        pernah_dilihat = {}
        for posisi, kunci in enumerate(kumpulan_kunci):
            if kunci is None:
                continue
            if kunci in pernah_dilihat:
                a = akar(posisi)
                b = akar(pernah_dilihat[kunci])
                induk[max(a, b)] = min(a, b)
            else:
                pernah_dilihat[kunci] = posisi

    akar_semua = [akar(i) for i in range(len(induk))]
    kode, _ = pd.factorize(np.asarray(akar_semua), sort=False)
    return pd.Series([f'G{v + 1:03d}' for v in kode], name='kelompok')

metadata = data[['name', 'address', 'latitude_longitude']].copy()
metadata.insert(0, 'baris_data', np.arange(1, len(data) + 1))
metadata['alamat_key'] = metadata['address'].map(kunci_alamat)
metadata['koordinat_key'] = metadata['latitude_longitude'].map(kunci_koordinat)
metadata['kelompok'] = bentuk_kelompok(metadata['alamat_key'], metadata['koordinat_key'])

# Gabungkan listing dengan alamat atau koordinat sama.
metadata = metadata.loc[lengkap].reset_index(drop=True)
data = data.loc[lengkap].reset_index(drop=True)
data[list(BINER)] = data[list(BINER)].astype(int)
for kolom in KATEGORI_LAIN:
    if kolom != 'type':
        data[kolom] = data[kolom].astype(int)
assert data[NUMERIK + list(BINER) + list(KATEGORI_LAIN) + [TARGET]].notna().all().all()
for kolom in ['alamat_key', 'koordinat_key']:
    jumlah_grup_per_kunci = metadata.dropna(subset=[kolom]).groupby(kolom)['kelompok'].nunique()
    assert jumlah_grup_per_kunci.le(1).all(), f'Pengelompokan gagal pada {kolom}'

ukuran_kelompok = metadata.groupby('kelompok').size().sort_values(ascending=False)
print('Jumlah listing', len(data), '| jumlah kelompok', len(ukuran_kelompok))
print('Kelompok terbesar', int(ukuran_kelompok.max()), 'listing')
kelompok_berulang = ukuran_kelompok[ukuran_kelompok.gt(1)].index
display(metadata.loc[metadata['kelompok'].isin(kelompok_berulang),
                     ['baris_data', 'kelompok', 'name', 'address', 'latitude_longitude']])


# Pembagian data pengembangan dan uji

def audit_pemisahan(metadata_kiri, metadata_kanan):
    hasil = {}
    for kolom in ['kelompok', 'alamat_key', 'koordinat_key']:
        kiri = set(metadata_kiri[kolom].dropna())
        kanan = set(metadata_kanan[kolom].dropna())
        hasil[f'irisan_{kolom}'] = len(kiri & kanan)
    if any(hasil.values()):
        raise AssertionError(f'Terdapat kelompok atau identitas yang terpisah {hasil}')
    return hasil

if metadata['kelompok'].nunique() < 2:
    raise ValueError('Pembagian latih dan uji memerlukan setidaknya dua kelompok lengkap.')
pembagi_uji = GroupShuffleSplit(n_splits=1, test_size=PROPORSI_UJI_KELOMPOK, random_state=SEED)
indeks_dev, indeks_uji = next(pembagi_uji.split(data, groups=metadata['kelompok']))
audit_uji = audit_pemisahan(metadata.iloc[indeks_dev], metadata.iloc[indeks_uji])
assert not set(indeks_dev) & set(indeks_uji)
assert sorted(np.r_[indeks_dev, indeks_uji]) == list(range(len(data)))

data_dev = data.iloc[indeks_dev].copy()
meta_dev = metadata.iloc[indeks_dev].copy()
grup_dev = meta_dev['kelompok'].to_numpy()
data_uji = data.iloc[indeks_uji].copy()
meta_uji = metadata.iloc[indeks_uji].copy()

manifest = metadata[['baris_data', 'name', 'kelompok', 'alamat_key', 'koordinat_key']].copy()
manifest['bagian'] = 'uji'
manifest.loc[indeks_dev, 'bagian'] = 'pengembangan'

display(pd.DataFrame([
    {'bagian': 'pengembangan', 'listing': len(indeks_dev), 'kelompok': meta_dev['kelompok'].nunique()},
    {'bagian': 'uji', 'listing': len(indeks_uji), 'kelompok': meta_uji['kelompok'].nunique()}
]))
display(pd.DataFrame([audit_uji]))
if _args.cek_data_saja:
    print("Pemeriksaan data berhasil: 205 listing, kelompok dan pemisahan telah diaudit.")
    sys.exit(0)


# Distribusi harga

harga_dev = data_dev[TARGET]
display(harga_dev.describe().round(0).to_frame('harga_bulanan_Rp'))
q1, q3 = harga_dev.quantile([0.25, 0.75])
iqr = q3 - q1
bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
calon_pencilan = data_dev.loc[~harga_dev.between(bawah, atas), ['name', TARGET]]
print('Batas IQR', round(bawah), 'sampai', round(atas), 'rupiah')
print('Listing yang ditandai aturan IQR', len(calon_pencilan))
display(calon_pencilan)

rentang_dev = pd.cut(harga_dev, BINS_HARGA, labels=LABEL_HARGA, right=False)
komposisi_harga = rentang_dev.value_counts(sort=False).rename('jumlah_listing').to_frame()
komposisi_harga['persentase'] = (100 * komposisi_harga['jumlah_listing'] / len(data_dev)).round(2)
display(komposisi_harga)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
sns.histplot(x=harga_dev / 1e6, bins=15, ax=axes[0], color='steelblue')
axes[0].set(xlabel='Harga bulanan (juta rupiah)', ylabel='Jumlah listing', title='Distribusi harga pengembangan')
sns.boxplot(x=harga_dev / 1e6, ax=axes[1], color='lightblue')
axes[1].set(xlabel='Harga bulanan (juta rupiah)', title='Sebaran harga pengembangan')
plt.tight_layout()
simpan_grafik('01_distribusi_harga.png')


# Analisis fitur numerik

label_numerik = {JARAK_UB: 'Jarak ke UB (km)'}
label_numerik.update({'room_size': 'Luas kamar (m²)', 'min_periode': 'Minimum sewa (bulan)'})
baris_numerik = []
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (kolom, label) in zip(axes.flat, label_numerik.items()):
    pasangan = data_dev[[kolom, TARGET]].dropna()
    baris_numerik.append({'fitur': label, 'jumlah_pasangan': len(pasangan),
                          'korelasi': pasangan[kolom].corr(pasangan[TARGET])})
    ax.scatter(pasangan[kolom], pasangan[TARGET] / 1e6, alpha=0.6, s=20)
    ax.set(xlabel=label, ylabel='Harga (juta rupiah)', title=label)
plt.tight_layout()
simpan_grafik('02_hubungan_numerik.png')
display(pd.DataFrame(baris_numerik).round(3))


# Analisis fasilitas dan kategori

def ringkas_kategori(kolom, judul, ax):
    sementara = pd.DataFrame({'harga': data_dev[TARGET],
                               'kategori': data_dev[kolom].astype('string')})
    urutan = sorted(sementara['kategori'].unique().tolist())
    ringkasan = sementara.groupby('kategori')['harga'].agg(jumlah_listing='count', median_harga='median', rata_rata_harga='mean')
    ringkasan = ringkasan.reindex(urutan).reset_index()
    ringkasan.insert(0, 'fitur', judul)
    sementara['harga_juta'] = sementara['harga'] / 1e6
    sns.boxplot(data=sementara, x='kategori', y='harga_juta', order=urutan, ax=ax, color='lightblue')
    ax.set(title=judul, xlabel='', ylabel='Harga (juta rupiah)')
    ax.tick_params(axis='x', labelrotation=20)
    return ringkasan

ringkasan_fasilitas = []
fig, axes = plt.subplots(7, 2, figsize=(13, 21))
for ax, (kolom, judul) in zip(axes.flat, BINER.items()):
    ringkasan_fasilitas.append(ringkas_kategori(kolom, judul, ax))
plt.tight_layout()
simpan_grafik('03_fasilitas_biner.png')
display(pd.concat(ringkasan_fasilitas, ignore_index=True).round(0))

ringkasan_kategori = []
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, (kolom, judul) in zip(axes.flat, KATEGORI_LAIN.items()):
    ringkasan_kategori.append(ringkas_kategori(kolom, judul, ax))
plt.tight_layout()
simpan_grafik('04_kategori_nominal.png')
display(pd.concat(ringkasan_kategori, ignore_index=True).round(0))


# Korelasi fitur dan harga

fitur_eda = data_dev[NUMERIK + list(BINER)].astype(float).copy()
asal_eda = {kolom: kolom for kolom in fitur_eda}
for kolom in KATEGORI_LAIN:
    indikator = pd.get_dummies(data_dev[kolom], prefix=kolom, dtype=float)
    indikator.loc[data_dev[kolom].isna(), :] = np.nan
    asal_eda.update({nama: kolom for nama in indikator})
    fitur_eda = pd.concat([fitur_eda, indikator], axis=1)

hasil_korelasi_target = []
for kolom in fitur_eda:
    pasangan = pd.DataFrame({'fitur': fitur_eda[kolom], 'harga': harga_dev}).dropna()
    nilai = pasangan['fitur'].corr(pasangan['harga']) if pasangan['fitur'].nunique() > 1 else np.nan
    hasil_korelasi_target.append({'fitur': kolom, 'jumlah_pasangan': len(pasangan),
                                  'nilai_unik': pasangan['fitur'].nunique(), 'korelasi': nilai})
hasil_korelasi_target = pd.DataFrame(hasil_korelasi_target).set_index('fitur').sort_values('korelasi', ascending=False)
display(hasil_korelasi_target.round(3))
plt.figure(figsize=(9, 11))
sns.heatmap(hasil_korelasi_target[['korelasi']].dropna(), annot=True, fmt='.2f',
            cmap='RdBu_r', vmin=-1, vmax=1, center=0)
plt.title('Korelasi terhadap harga pada pengembangan')
plt.tight_layout()
simpan_grafik('05_korelasi_terhadap_harga.png')


# Korelasi antarfitur

antarfitur = data_dev[NUMERIK + list(BINER)].astype(float).copy()
asal_antarfitur = {kolom: kolom for kolom in antarfitur}
for kolom in KATEGORI_LAIN:
    indikator = pd.get_dummies(data_dev[kolom], prefix=kolom, drop_first=True, dtype=float)
    indikator.loc[data_dev[kolom].isna(), :] = np.nan
    asal_antarfitur.update({nama: kolom for nama in indikator})
    antarfitur = pd.concat([antarfitur, indikator], axis=1)
antarfitur = antarfitur.loc[:, antarfitur.nunique(dropna=True).gt(1)]
matriks_korelasi = antarfitur.corr(min_periods=3)
pasangan_korelasi = []
for a, b in combinations(antarfitur.columns, 2):
    if asal_antarfitur[a] != asal_antarfitur[b]:
        pasangan_korelasi.append({'fitur_A': a, 'fitur_B': b,
            'jumlah_pasangan': len(antarfitur[[a, b]].dropna()), 'korelasi': matriks_korelasi.loc[a, b]})
pasangan_korelasi = pd.DataFrame(pasangan_korelasi, columns=['fitur_A', 'fitur_B', 'jumlah_pasangan', 'korelasi']).dropna(subset=['korelasi'])
pasangan_korelasi['korelasi_absolut'] = pasangan_korelasi['korelasi'].abs()
display(pasangan_korelasi.sort_values('korelasi_absolut', ascending=False).head(20).round(3))
plt.figure(figsize=(14, 12))
sns.heatmap(matriks_korelasi, mask=np.triu(np.ones_like(matriks_korelasi, dtype=bool)),
            cmap='RdBu_r', vmin=-1, vmax=1, center=0)
plt.xticks(fontsize=7)
plt.yticks(fontsize=7)
plt.title('Korelasi antarfitur pada pengembangan')
plt.tight_layout()
simpan_grafik('06_korelasi_antarfitur.png')


# Fitur pemodelan

fitur_kategori = list(KATEGORI_LAIN)
fitur_biner = [k for k in BINER if data_dev[k].nunique() > 1]
fitur_dikeluarkan = [k for k in BINER if k not in fitur_biner]
fitur_model = NUMERIK + fitur_biner + fitur_kategori
X_dev = data_dev[fitur_model].copy()
y_dev = data_dev[TARGET].astype(float).copy()
X_uji = data_uji[fitur_model].copy()
y_uji = data_uji[TARGET].astype(float).copy()
assert not set(fitur_model) & set(['name', 'address', 'latitude_longitude', 'kelompok', TARGET] + list(FURNITUR))
print('Fitur yang dikeluarkan karena konstan', fitur_dikeluarkan)
print('Ukuran X pengembangan', X_dev.shape, '| X uji', X_uji.shape)
display(pd.DataFrame({'fitur': fitur_model, 'jenis': ['numerik'] * len(NUMERIK) + ['biner 0/1'] * len(fitur_biner) + ['kategori nominal'] * len(fitur_kategori)}))


# Pipeline preprocessing

def label_kategori(tabel):
    return tabel.astype(str)

preprocessor = ColumnTransformer([
    ('numerik', StandardScaler(), NUMERIK),
    ('biner', 'passthrough', fitur_biner),
    ('kategori', OneHotEncoder(categories=[DOMAIN[k] for k in fitur_kategori],
                               drop='first', sparse_output=False), fitur_kategori)
])
preprocessor_catboost = ColumnTransformer([
    ('angka', 'passthrough', NUMERIK + fitur_biner),
    ('kategori', FunctionTransformer(label_kategori, feature_names_out='one-to-one'), fitur_kategori)
], verbose_feature_names_out=False).set_output(transform='pandas')

def beri_nama_fitur(angka):
    return pd.DataFrame(angka, columns=[f'fitur_{i}' for i in range(angka.shape[1])])

def buat_pipeline(model):
    pengolah = preprocessor_catboost if isinstance(model, CatBoostRegressor) else preprocessor
    langkah = [('preprocessing', clone(pengolah))]
    if isinstance(model, LGBMRegressor):
        langkah.append(('nama_fitur', FunctionTransformer(beri_nama_fitur)))
    langkah.append(('model', clone(model)))
    return Pipeline(langkah)

contoh = X_dev.head()
pratinjau = clone(preprocessor).fit(X_dev)
display(contoh)
display(pd.DataFrame(pratinjau.transform(contoh), columns=pratinjau.get_feature_names_out(),
                     index=contoh.index).round(3))


# Validasi 5-fold berkelompok

if len(np.unique(grup_dev)) < JUMLAH_FOLD:
    raise ValueError('Jumlah kelompok pengembangan belum mencukupi untuk lima fold.')
pembagi_cv = GroupKFold(n_splits=JUMLAH_FOLD, shuffle=True, random_state=SEED)
fold_cv = list(pembagi_cv.split(X_dev, y_dev, groups=grup_dev))
audit_fold = []
jumlah_giliran = np.zeros(len(X_dev), dtype=int)
manifest['fold_validasi'] = -1

for nomor, (a, b) in enumerate(fold_cv, 1):
    hasil_audit = audit_pemisahan(meta_dev.iloc[a], meta_dev.iloc[b])
    jumlah_giliran[b] += 1
    manifest.loc[indeks_dev[b], 'fold_validasi'] = nomor
    audit_fold.append({'fold_cv': nomor, 'listing_latih': len(a), 'listing_validasi': len(b),
        'kelompok_latih': len(np.unique(grup_dev[a])), 'kelompok_validasi': len(np.unique(grup_dev[b])),
        'validasi_harga_minimal_2_juta': int(y_dev.iloc[b].ge(BATAS_HARGA_MAHAL).sum()), **hasil_audit})

assert (jumlah_giliran == 1).all()
display(pd.DataFrame(audit_fold))
print('Setiap listing pengembangan memperoleh tepat satu giliran validasi.')
contoh_kelompok = manifest.loc[manifest['bagian'].eq('pengembangan')].copy()
berulang = contoh_kelompok['kelompok'].duplicated(keep=False)
display(contoh_kelompok.loc[berulang, ['baris_data', 'name', 'kelompok', 'fold_validasi']]
        .sort_values(['kelompok', 'baris_data']).head(12))


# Metrik evaluasi dan baseline

def hitung_metrik(aktual, prediksi):
    aktual = np.asarray(aktual, dtype=float)
    prediksi = np.asarray(prediksi, dtype=float)
    if not np.isfinite(prediksi).all():
        raise ValueError('Prediksi mengandung nilai yang belum terisi atau tidak hingga.')
    mahal = aktual >= BATAS_HARGA_MAHAL
    mae_mahal = np.mean(np.abs(aktual[mahal] - prediksi[mahal])) if mahal.any() else np.nan
    proporsi_under = np.mean(prediksi[mahal] < aktual[mahal]) * 100 if mahal.any() else np.nan
    return {'MAE_Rp': mean_absolute_error(aktual, prediksi),
            'RMSE_Rp': np.sqrt(mean_squared_error(aktual, prediksi)),
            'MAPE_persen': 100 * mean_absolute_percentage_error(aktual, prediksi),
            'R2': r2_score(aktual, prediksi) if len(aktual) > 1 else np.nan,
            'jumlah_mahal': int(mahal.sum()), 'MAE_mahal_Rp': mae_mahal,
            'underprediction_mahal_persen': proporsi_under,
            'prediksi_nonpositif': int((prediksi <= 0).sum())}

def evaluasi_per_rentang(aktual, prediksi):
    tabel = pd.DataFrame({'aktual': np.asarray(aktual), 'prediksi': np.asarray(prediksi)})
    tabel['rentang'] = pd.cut(tabel['aktual'], BINS_HARGA, labels=LABEL_HARGA, right=False)
    tabel['galat_absolut'] = (tabel['aktual'] - tabel['prediksi']).abs()
    tabel['galat_kuadrat'] = (tabel['aktual'] - tabel['prediksi']) ** 2
    tabel['APE'] = 100 * tabel['galat_absolut'] / tabel['aktual']
    tabel['galat_bertanda'] = tabel['prediksi'] - tabel['aktual']
    ringkasan = tabel.groupby('rentang', observed=False).agg(
        jumlah_listing=('aktual', 'size'), MAE_Rp=('galat_absolut', 'mean'),
        MSE=('galat_kuadrat', 'mean'), MAPE_persen=('APE', 'mean'),
        bias_Rp=('galat_bertanda', 'mean'))
    ringkasan['RMSE_Rp'] = np.sqrt(ringkasan.pop('MSE'))
    return ringkasan

def evaluasi_lima_fold(estimator):
    prediksi = np.full(len(y_dev), np.nan)
    skor_fold = []
    for nomor, (latih, validasi) in enumerate(fold_cv, 1):
        model = clone(estimator).fit(X_dev.iloc[latih], y_dev.iloc[latih])
        prediksi[validasi] = model.predict(X_dev.iloc[validasi])
        skor_fold.append({
            'fold': nomor,
            'MAE_latih_Rp': mean_absolute_error(y_dev.iloc[latih], model.predict(X_dev.iloc[latih])),
            'MAE_validasi_Rp': mean_absolute_error(y_dev.iloc[validasi], prediksi[validasi])
        })
    mae_cv = np.mean([s['MAE_validasi_Rp'] for s in skor_fold])
    return mae_cv, prediksi, skor_fold

BASELINE = {'Baseline median': 'median', 'Baseline mean': 'mean'}
prediksi_oof = {}
ringkasan_model = []
catatan_fold = []
parameter_terbaik = {}

def catat_kandidat(nama, parameter, hasil):
    mae_cv, prediksi, skor_fold = hasil
    parameter_terbaik[nama] = parameter
    prediksi_oof[nama] = prediksi
    catatan_fold.extend([{'model': nama, **s} for s in skor_fold])
    ringkasan_model.append({'model': nama, 'MAE_CV_5fold_Rp': mae_cv, **hitung_metrik(y_dev, prediksi)})

for nama, strategi in BASELINE.items():
    hasil = evaluasi_lima_fold(DummyRegressor(strategy=strategi))
    catat_kandidat(nama, {'strategy': strategi}, hasil)

display(pd.DataFrame(ringkasan_model).round(3))
display(evaluasi_per_rentang(y_dev, prediksi_oof['Baseline median']).round(2))


# Kandidat model dan parameter

KANDIDAT = {
    'CatBoost': (CatBoostRegressor(iterations=200, loss_function='RMSE',
        cat_features=tuple(fitur_kategori), boosting_type='Ordered', random_seed=SEED,
        thread_count=1, verbose=False, allow_writing_files=False), {
        'model__depth': [3, 5],
        'model__learning_rate': [0.03, 0.10],
        'model__l2_leaf_reg': [3, 10]
    }),
    'LightGBM': (LGBMRegressor(objective='regression', n_estimators=200,
        reg_lambda=1.0, random_state=SEED, n_jobs=1, verbosity=-1,
        deterministic=True, force_col_wise=True), {
        'model__num_leaves': [7, 15],
        'model__min_child_samples': [5, 15],
        'model__learning_rate': [0.03, 0.10]
    }),
    'XGBoost': (XGBRegressor(objective='reg:squarederror', tree_method='hist',
        min_child_weight=3, reg_lambda=1, subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=1, verbosity=0), {
        'model__n_estimators': [150, 300],
        'model__max_depth': [2, 3],
        'model__learning_rate': [0.03, 0.10]
    }),
    'Random Forest': (RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1), {
        'model__min_samples_leaf': [1, 3],
        'model__max_depth': [None, 6],
        'model__max_features': [0.7, 1.0]
    }),
    'MLR': (LinearRegression(), {})
}

display(pd.DataFrame([
    {'model': nama, 'kombinasi_parameter': len(ParameterGrid(param))}
    for nama, (_, param) in KANDIDAT.items()
]))


# Pencarian dan perbandingan model

waktu_mulai = time.perf_counter()
for nama, (model_dasar, grid) in KANDIDAT.items():
    print('Mengevaluasi', nama, flush=True)
    hasil_terbaik = None
    with threadpool_limits(limits=1):
        for parameter in ParameterGrid(grid):
            estimator = buat_pipeline(model_dasar).set_params(**parameter)
            hasil = evaluasi_lima_fold(estimator)
            if hasil_terbaik is None or hasil[0] < hasil_terbaik[0]:
                hasil_terbaik = hasil
                pilihan = parameter
    catat_kandidat(nama, pilihan, hasil_terbaik)

print('Durasi pencarian', round((time.perf_counter() - waktu_mulai) / 60, 2), 'menit')
perbandingan_model = pd.DataFrame(ringkasan_model).sort_values('MAE_CV_5fold_Rp', kind='stable').reset_index(drop=True)
display(perbandingan_model.round(3))


# Diagnosis hasil validasi

hasil_per_fold = pd.DataFrame(catatan_fold)
diagnosis_model = hasil_per_fold.groupby('model').agg(
    MAE_latih_rata_Rp=('MAE_latih_Rp', 'mean'),
    MAE_validasi_rata_Rp=('MAE_validasi_Rp', 'mean'),
    simpangan_MAE_validasi_Rp=('MAE_validasi_Rp', 'std')
)
diagnosis_model['selisih_validasi_latih_Rp'] = diagnosis_model['MAE_validasi_rata_Rp'] - diagnosis_model['MAE_latih_rata_Rp']
display(diagnosis_model.round(0))
display(hasil_per_fold.round(0))

nama_terbaik = perbandingan_model.iloc[0]['model']
print('Kandidat dengan rata-rata MAE 5-fold terendah', nama_terbaik)
display(evaluasi_per_rentang(y_dev, prediksi_oof[nama_terbaik]).round(2))

display(pd.Series(parameter_terbaik, name='parameter_terpilih').to_frame())

fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.barh(perbandingan_model['model'][::-1], perbandingan_model['MAE_CV_5fold_Rp'][::-1] / 1000, color='steelblue')

labels = [f"Rp{val:,.0f}".replace(",", ".") for val in perbandingan_model['MAE_CV_5fold_Rp'][::-1]]
ax.bar_label(bars, labels=labels, padding=5, fontsize=9, fontweight='bold')

ax.set(xlabel='Rata-rata MAE 5-fold (ribu rupiah)', title='Perbandingan pada kelompok validasi yang sama')
ax.set_xlim(0, max(perbandingan_model['MAE_CV_5fold_Rp'] / 1000) * 1.25)

plt.tight_layout()
simpan_grafik('07_perbandingan_model.png')
perbandingan_model.to_csv(OUTPUT_DIR / 'perbandingan_model_5fold.csv', index=False)
hasil_per_fold.to_csv(OUTPUT_DIR / 'evaluasi_per_fold.csv', index=False)


# Pelatihan model akhir

nama_terpilih = str(perbandingan_model.iloc[0]['model'])
parameter_final = parameter_terbaik[nama_terpilih]
if nama_terpilih in BASELINE:
    model_final = DummyRegressor(**parameter_final)
else:
    model_final = buat_pipeline(KANDIDAT[nama_terpilih][0]).set_params(**parameter_final)

with threadpool_limits(limits=1):
    model_final.fit(X_dev, y_dev)

keputusan_sebelum_uji = {
    'model': nama_terpilih, 'parameter': parameter_final,
    'kriteria': 'rata-rata MAE lima fold minimum',
    'seed': SEED, 'sha256_dataset': hash_sumber,
    'listing_pengembangan': len(X_dev), 'listing_uji': len(X_uji),
    'aturan_kelompok': 'alamat sama ATAU koordinat sama, termasuk hubungan transitif'
}
print(json.dumps(keputusan_sebelum_uji, indent=2, ensure_ascii=False, default=str))
(OUTPUT_DIR / 'konfigurasi_eksperimen.json').write_text(
    json.dumps(keputusan_sebelum_uji, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
manifest.to_csv(OUTPUT_DIR / 'manifest_pembagian_data.csv', index=False)


# Evaluasi data uji

with threadpool_limits(limits=1):
    prediksi_uji = model_final.predict(X_uji)
    prediksi_latih_final = model_final.predict(X_dev)

hasil_uji = hitung_metrik(y_uji, prediksi_uji)
hasil_uji_pembanding = [{'model': f'Terpilih — {nama_terpilih}', **hasil_uji}]
for nama, strategi in BASELINE.items():
    pembanding = DummyRegressor(strategy=strategi).fit(X_dev, y_dev)
    hasil_uji_pembanding.append({'model': nama, **hitung_metrik(y_uji, pembanding.predict(X_uji))})
display(pd.DataFrame(hasil_uji_pembanding).round(3))
display(evaluasi_per_rentang(y_uji, prediksi_uji).round(2))

perbandingan_tahap = pd.DataFrame([
    {'tahap': 'Latihan akhir', **hitung_metrik(y_dev, prediksi_latih_final)},
    {'tahap': 'Validasi 5-fold (prediksi gabungan)', **hitung_metrik(y_dev, prediksi_oof[nama_terpilih])},
    {'tahap': 'Uji berkelompok', **hasil_uji}
])
display(perbandingan_tahap.round(3))

tabel_prediksi_uji = meta_uji[['baris_data', 'name', 'kelompok']].copy()
tabel_prediksi_uji['aktual'] = y_uji.to_numpy()
tabel_prediksi_uji['prediksi'] = prediksi_uji
tabel_prediksi_uji['galat_bertanda'] = prediksi_uji - y_uji.to_numpy()
tabel_prediksi_uji['galat_absolut'] = tabel_prediksi_uji['galat_bertanda'].abs()
tabel_prediksi_uji['APE_persen'] = 100 * tabel_prediksi_uji['galat_absolut'] / tabel_prediksi_uji['aktual']
display(tabel_prediksi_uji.sort_values('galat_absolut', ascending=False).head(10).round(2))
pd.DataFrame(hasil_uji_pembanding).to_csv(OUTPUT_DIR / 'evaluasi_uji_vs_baseline.csv', index=False)
evaluasi_per_rentang(y_uji, prediksi_uji).reset_index().to_csv(
    OUTPUT_DIR / 'evaluasi_per_rentang_uji.csv', index=False)
tabel_prediksi_uji.to_csv(OUTPUT_DIR / 'prediksi_listing_uji.csv', index=False)


# Visualisasi kesalahan

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(y_uji / 1e6, prediksi_uji / 1e6, alpha=0.75)
batas_plot = [min(y_uji.min(), np.min(prediksi_uji)) / 1e6, max(y_uji.max(), np.max(prediksi_uji)) / 1e6]
axes[0].plot(batas_plot, batas_plot, color='black', linestyle='--')
axes[0].set(xlabel='Harga aktual (juta rupiah)', ylabel='Prediksi (juta rupiah)', title='Aktual dan prediksi data uji')
axes[1].scatter(y_uji / 1e6, (prediksi_uji - y_uji.to_numpy()) / 1000, alpha=0.75)
axes[1].axhline(0, color='black', linestyle='--')
axes[1].set(xlabel='Harga aktual (juta rupiah)', ylabel='Prediksi − aktual (ribu rupiah)', title='Arah kesalahan data uji')
plt.tight_layout()
simpan_grafik('08_kesalahan_uji.png')

uji_mahal = tabel_prediksi_uji.loc[tabel_prediksi_uji['aktual'].ge(BATAS_HARGA_MAHAL)]
print('Listing uji harga minimal Rp2 juta', len(uji_mahal))
print('Jumlah yang diprediksi terlalu rendah', int(uji_mahal['galat_bertanda'].lt(0).sum()))
display(uji_mahal.round(2))


# Contoh perhitungan

contoh_manual = tabel_prediksi_uji.sort_values('baris_data').head(5).copy()
contoh_manual['galat_kuadrat'] = contoh_manual['galat_bertanda'] ** 2
display(contoh_manual[['baris_data', 'aktual', 'prediksi', 'galat_absolut', 'galat_kuadrat', 'APE_persen']].round(2))
n_contoh = len(contoh_manual)
print('Jumlah contoh', n_contoh)
print('MAE contoh', round(contoh_manual['galat_absolut'].sum() / n_contoh, 2), 'rupiah')
print('MAPE contoh', round(contoh_manual['APE_persen'].sum() / n_contoh, 2), 'persen')
print('RMSE contoh', round(np.sqrt(contoh_manual['galat_kuadrat'].sum() / n_contoh), 2), 'rupiah')


# Contoh prediksi

contoh_masukan = X_dev.iloc[[0]].copy()
if contoh_masukan.isna().any().any():
    raise ValueError('Lengkapi seluruh fitur sebelum melakukan prediksi.')
display(contoh_masukan)
with threadpool_limits(limits=1):
    harga_contoh = model_final.predict(contoh_masukan)[0]
print('Prediksi harga contoh masukan', round(harga_contoh), 'rupiah per bulan')


# Ringkasan hasil

mae_validasi = float(perbandingan_model.iloc[0]['MAE_CV_5fold_Rp'])
teks_ringkasan = (
    f"Model dengan rata-rata MAE 5-fold terendah pada percobaan ini adalah **{nama_terpilih}**, "
    f"dengan MAE **Rp{mae_validasi:,.0f}**. "
    f"MAE uji berkelompok sebesar **Rp{hasil_uji['MAE_Rp']:,.0f}**, RMSE **Rp{hasil_uji['RMSE_Rp']:,.0f}**, "
    f"MAPE **{hasil_uji['MAPE_persen']:.2f}%**, dan R² **{hasil_uji['R2']:.3f}**. "
    f"Data uji memuat **{hasil_uji['jumlah_mahal']} listing** dengan harga minimal Rp2 juta. "
    f"Dari **{len(data_asli)} listing awal**, **{len(audit_baris)}** dihapus. Evaluasi memakai **{len(X_dev)} listing pengembangan** dan **{len(X_uji)} listing uji**, "
    f"dari **{metadata['kelompok'].nunique()} kelompok** keseluruhan."
)
if hasil_uji['jumlah_mahal'] > 0:
    teks_ringkasan += (
        f" Pada kelompok uji harga minimal Rp2 juta, MAE sebesar **Rp{hasil_uji['MAE_mahal_Rp']:,.0f}** "
        f"dan **{hasil_uji['underprediction_mahal_persen']:.1f}%** listing diprediksi terlalu rendah. "
        "Kesalahan kelompok harga atas perlu dicantumkan bersama hasil keseluruhan."
    )
else:
    teks_ringkasan += ' Bagian uji ini belum memiliki contoh harga minimal Rp2 juta.'
print(teks_ringkasan)
(OUTPUT_DIR / 'ringkasan_hasil.md').write_text(teks_ringkasan + '\n', encoding='utf-8')
print('\nSeluruh hasil tersimpan di:', OUTPUT_DIR)
