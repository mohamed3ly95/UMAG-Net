# سياسة "الكود الأصلي" — القرار النهائي

الهدف: كل موديل في المقارنة يكون **إما كود المؤلفين**، أو إعادة تنفيذ **معلَن عنها
بالسبب**. مفيش بند ثالث.

---

## 1. الموديلات اللي بتستخدم كود أصلي (7)

| الموديل | المصدر | كيف |
|---|---|---|
| SAM-Med2D | OpenGVLab | API الرسمي |
| UniverSeg | JJGO/UniverSeg | الإصدار الرسمي (v1) |
| VMUNet | JCruan519/VM-UNet | `git clone` |
| H-vmunet | wurenkai/H-vmunet | `git clone` |
| MISSFormer | ريبو المؤلفين | port لوحدات `MF_MiT` / `MF_Bridge` / `MF_Decoder` |
| DiffSeg-Med | CheneyNine/DiffSeg | محمّل أصلي |
| **nnU-Net** | **MIC-DKFZ/nnunetv2** | **`run_nnunet_official.py` — framework كامل** |

## 2. موديل جزئي (1)

| الموديل | الوضع |
|---|---|
| **nnSAM** | MobileSAM encoder **رسمي**، لكن الـ level-set head والـ 2D adaptation إعادة تنفيذ. إصدار المؤلفين (Kent0n-Li/nnSAM) هو **إضافة على nnU-Net ثلاثي الأبعاد**، مش backbone ثنائي الأبعاد. |

## 3. إعادة تنفيذ — لا يوجد كود عام (4)

| الموديل | الدليل |
|---|---|
| U-Net | مفيش "نسخة رسمية" — المرجع هو ورقة 2015 |
| UNet++ | نفس السبب |
| **UM-Mamba** | دورت على DBLP + CrossRef + GitHub: ورقة CVIU 2025، **مفيش ريبو** |
| **BAM-UNet** | ورقة ESWA 2026، **مفيش ريبو** |

> ده مش تقصير مننا — ده وضع الأدبيات. الحل الوحيد: مراسلة المؤلفين، أو الإفصاح.

---

## 4. تصميم التجربة بعد التصحيح: مسارين

### المسار A — البروتوكول الموحّد (uniform)
كل الموديلات في نفس الـ loop: نفس الـ loss، AdamW، 20 epoch، نفس الـ augmentation.
- U-Net, UNet++, MISSFormer, VMUNet, H-vmunet, BAM-UNet, UM-Mamba,
  SAM-Med2D, UniverSeg, **UMAG-Net**

### المسار B — البروتوكول الأصلي (native)
الموديلات اللي بتتقاس بأسلوبها الأصلي، على **نفس التقسيم**:
- **nnU-Net** (`nnunetv2`): يخطط نفسه، 1000 epoch (أو `nnUNetTrainer_250epochs`)،
  اختيار الـ checkpoint حسب الـ validation
- **nnSAM**: إضافة nnU-Net + MobileSAM — لو اشتغل في بيئة Kaggle

المسار B **مش ظلم للمقارنة** — بالعكس: تشغيل nnU-Net بـ 20 epoch هو اللي ظلم
في النسخة القديمة.

---

## 5. السكربت الجديد

**`run_nnunet_official.py`**

```bash
# تحويل وتحقق فقط (بدون تدريب)
python run_nnunet_official.py --dataset-root /kaggle/working/dataset --dry-run

# تدريب fold 0 بالجدول الأصلي (1000 epoch)
python run_nnunet_official.py --dataset-root /kaggle/working/dataset

# أسرع للمقارنة: 250 epoch
python run_nnunet_official.py --trainer nnUNetTrainer_250epochs
```

### ما يفعله

1. **تحويل** التقسيم لصيغة nnU-Net:
   `imagesTr/<case>_0000.png` + `labelsTr/<case>.png` + `dataset.json`
2. **`splits_final.json`**: fold 0 = تقسيمنا بالظبط (train/val)، وفolds 1–4 =
   cross-validation على **نفس الـ pool** (train+val) — فالـ test مش بيتلمس أبداً
3. **Assertion ضد التسريب**: يتحقق إن مفيش case من الـ test دخل أي fold
4. `nnUNetv2_plan_and_preprocess` → `nnUNetv2_train` → `nnUNetv2_predict`
5. **تقييم** بنفس معادلات الورقة (Dice/IoU/HD95 + `_fg`) → `nnunet_official.csv`

### مُختبر فعلياً

| الاختبار | النتيجة |
|---|---|
| التحويل على 4 داتاسيت | ✅ 30/8/9/15 pair في `imagesTr` |
| `dataset.json` و `splits_final.json` | ✅ صالحين |
| **كشف التسريب** | ✅ اشتغل فعلاً وكشف bug في تسمية الـ cases (اتصلح) |
| التقييم بمخرجات مثالية | ✅ Dice=1.0000, HD95=0.00 |
| الحالات الفارغة | ✅ بتتحسب في `n_empty` وبتستثنى من `_fg` |

> **مهم:** أسماء الـ cases بقت مبدوءة بـ `tr`/`va`/`te`. قبل كده كانت `case00000`
> بتتكرر في كل split، وده كان هيخلّي صورة test تكتب فوق صورة train — والـ assertion
> هو اللي كشفها.

---

## 6. اللي لازم يتكتب في الورقة

1. **جدول 3**: nnU-Net و nnSAM يتعلّموا كـ "native-protocol".
2. **كابشن الجداول**: *"nnU-Net was trained with its official framework and
   schedule on the same splits; all other entries use the uniform protocol."*
3. **الـ Limitations**: إن مقارنة عبر بروتوكولين مختلفة، وإن ده لصالح nnU-Net
   مش ضده.
4. **BAM-UNet / UM-Mamba**: جملة صريحة إنه مفيش كود عام وقت الكتابة.

---

## 7. لو nnSAM الرسمي مش هيشتغل

الخيار: نحذفه من المقارنة ونكتب "ten baselines" — أصدق من ادعاء إننا شغلنا كوده.
