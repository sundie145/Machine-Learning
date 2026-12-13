# รายงานการทดลอง EEG Clustering


ศึกษา K-Means กับชุดข้อมูล EEG สองชุดแยกกัน เพราะโครงสร้างข้อมูลต่างกัน โดยทดสอบตัวปรับมาตราส่วน **Standard / MinMax / Robust** และจำนวนกลุ่ม **k=2 ถึง 6** แล้วนำกราฟหลายตัวมาเรียง **ในรูปเดียว** ตามรูปแบบตัวอย่าง

## ข้อมูลที่ใช้

| ไฟล์ | จำนวน | เนื้อหา | การจัดกลุ่ม |
|---|---|---|---|
| `data/features_raw.csv` | 8,064 แถว, 32 ช่อง EEG | ค่าสัญญาณดิบ ไม่มี label | แบ่ง 63 ช่วง ช่วงละ 128 แถว สกัด 160 คุณลักษณะ |
| `data/eeg_dataset.csv` | 2,000 แถว, 12 คอลัมน์ | EEG summary + label valence, arousal, stress | ใช้ eeg_mean, eeg_std, eeg_max, eeg_min เป็น input; ใช้ stress ประเมินภายหลัง |

> **หมายเหตุ:** ไฟล์ทั้งสองไม่มีรหัสร่วมสำหรับจับคู่แถว จึงวิเคราะห์แยกกัน ไม่เชื่อมข้อมูลโดยคาดเดา


## ผลการทดลองและการอภิปราย

ชุด EEG ที่มีป้ายกำกับ stress

![กราฟสามช่อง: Silhouette, ARI และ Purity เทียบ stress](figures/stress_tuning_3panels.png)

กราฟนี้ประกอบด้วย 3 ช่องในภาพเดียว: **Silhouette**, **ARI เทียบป้ายกำกับ stress** และ **Purity เทียบป้ายกำกับ stress** โดยแต่ละช่องเปรียบเทียบตัวปรับมาตราส่วนทั้ง 3 แบบ

![กราฟ PCA สองช่องของชุด stress](figures/stress_pca_2panels.png)

**Silhouette สูงสุด:** 0.1989 (scaler=minmax, k=2)

**ข้อค้นพบ:** ค่า ARI ใกล้ศูนย์ แสดงว่ากลุ่มจาก EEG 4 คุณลักษณะไม่สอดคล้องกับป้ายกำกับ stress อย่างชัดเจนในการทดลองนี้ ค่า Purity ไม่ใช่ Accuracy และไม่ใช่ผลตรวจวินิจฉัย

## 2. ผลทดลองชุดสัญญาณ EEG ดิบ

![กราฟสามช่อง: Silhouette, Davies-Bouldin และ Inertia](figures/raw_tuning_3panels.png)

กราฟสามช่องในรูปเดียวแสดง **Silhouette**, **Davies-Bouldin Index** และ **Inertia** โดยไม่รายงาน ARI หรือ Purity เพราะไม่มี label จริง

![กราฟ PCA สองช่องของสัญญาณดิบ](figures/raw_pca_2panels.png)

**Silhouette สูงสุด:** 0.6165 (scaler=robust, k=2)

## 3. ตารางผลการทดลอง

### ข้อมูล EEG สรุป (stress)

| Scaler | k | Silhouette | ARI | Purity |
|---|---:|---:|---:|---:|
| standard | 2 | 0.1882 | -0.0005 | 0.3495 |
| standard | 3 | 0.1849 | -0.0000 | 0.3585 |
| standard | 4 | 0.1869 | 0.0006 | 0.3600 |
| standard | 5 | 0.1930 | -0.0002 | 0.3580 |
| standard | 6 | 0.1812 | 0.0004 | 0.3640 |
| minmax | 2 | 0.1989 | -0.0003 | 0.3495 |
| minmax | 3 | 0.1891 | -0.0001 | 0.3525 |
| minmax | 4 | 0.1946 | -0.0002 | 0.3550 |
| minmax | 5 | 0.1913 | -0.0004 | 0.3575 |
| minmax | 6 | 0.1764 | 0.0004 | 0.3660 |
| robust | 2 | 0.1978 | -0.0005 | 0.3495 |
| robust | 3 | 0.1920 | -0.0001 | 0.3550 |
| robust | 4 | 0.1843 | 0.0002 | 0.3575 |
| robust | 5 | 0.1902 | -0.0004 | 0.3575 |
| robust | 6 | 0.1769 | -0.0001 | 0.3610 |

ตารางเต็ม: [`results/stress_tuning.csv`](results/stress_tuning.csv)

### ข้อมูล EEG ดิบ

| Scaler | k | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|
| standard | 2 | 0.4957 | 0.9591 |
| standard | 3 | 0.3469 | 1.3759 |
| standard | 4 | 0.3442 | 1.1829 |
| standard | 5 | 0.3339 | 1.1562 |
| standard | 6 | 0.2281 | 1.3672 |
| minmax | 2 | 0.5555 | 0.7299 |
| minmax | 3 | 0.3813 | 1.2089 |
| minmax | 4 | 0.3753 | 1.1568 |
| minmax | 5 | 0.3666 | 0.9967 |
| minmax | 6 | 0.2443 | 1.4766 |
| robust | 2 | 0.6165 | 0.7031 |
| robust | 3 | 0.5604 | 0.9942 |
| robust | 4 | 0.3578 | 1.2267 |
| robust | 5 | 0.3302 | 1.1051 |
| robust | 6 | 0.3367 | 1.0735 |

ตารางเต็ม: [`results/raw_tuning.csv`](results/raw_tuning.csv)


## สรุป

K-Means ใช้จัดกลุ่มลักษณะ EEG ได้โดยไม่ต้องใช้ label ระหว่างฝึก แต่ผลการจัดกลุ่มไม่ได้แปลว่าสามารถจำแนก stress ได้ดี ควรใช้ทั้งตัวชี้วัดภายในกลุ่มและการเปรียบเทียบกับ label เพื่ออภิปรายผลอย่างระมัดระวัง
