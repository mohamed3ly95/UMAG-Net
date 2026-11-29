# فحص موديلات المقارنة — التقرير النهائي

**السكربت:** `code/v3_pipeline/test_models.py`
**الطريقة:** استيراد فعلي للـ benchmark + بناء كل موديل + forward على `1×1×256×256` + مقارنة شكل المخرج.
**البيئة المحلية:** CPU، بدون `mamba_ssm` (يعني أي فشل بسبب mamba هنا متوقّع، والاختبار الحقيقي على Kaggle).

---

## النتيجة

| # | الموديل | Params | الحالة | المتطلبات |
|---|---|---|---|---|
| 1 | UMAG-Net | 10.72M | ✅ OK | — |
| 2 | U-Net | 4.37M | ✅ OK | — |
| 3 | UNet++ | 5.06M | ✅ OK | — |
| 4 | nnU-Net | 20.61M | ✅ OK | — |
| 5 | MISSFormer | 42.33M | ✅ OK | — |
| 6 | UM-Mamba | 16.42M | ✅ OK | **إعادة تنفيذ** — مش الكود الرسمي |
| 7 | UniverSeg-v2 | 1.18M | ✅ OK | يحتاج `set_support()` قبل أول forward — الكود بيستدعيها من الـ train split |
| 8 | DiffSeg-Med | 27.60M | ✅ OK | مش مستخدم في الورقة |
| 9 | nnSAM | 14.51M | ✅ OK | **بيستنسخ MobileSAM من GitHub** (~27MB، مرة واحدة) |
| 10 | SAM-Med2D | 271M | ⏸️ لم يُختبر | **بينزّل checkpoint ~400MB من HuggingFace** |
| 11 | VMUNet | — | ❌ FAIL | `selective_scan_fn` → يحتاج **mamba_ssm** + repo |
| 12 | H-vmunet | — | ❌ FAIL | يحتاج **mamba_ssm** + `causal_conv1d` |
| 13 | BAM-UNet | — | ❌ FAIL | يحتاج **mamba_ssm** صريحاً |

كل الموديلات الشغالة بترجع نفس الـ contract: `{"seg", "ds3", "ds2"}` بشكل `(1,1,256,256)`.

---

## الثلاثة اللي فشلوا — القرار

`mamba_ssm` و`causal_conv1d` حزم CUDA بتتبني من المصدر. على Kaggle T4 ممكن تنجح، وممكن تفشل حسب نسخة torch/CUDA.

### جرّب ده الأول (5 دقايق، على Kaggle)

```python
!pip install -q causal-conv1d --no-build-isolation
!pip install -q mamba-ssm --no-build-isolation
import mamba_ssm; print("mamba_ssm", mamba_ssm.__version__)
```

لو نجح → **13/13 شغالين**، كمّل عادي.

لو فشل (رسالة `nvcc` أو `CUDA_HOME` أو version mismatch):

| الخيار | الأثر |
|---|---|
| **أ. تشغيل الـ 3 على Colab** بنفس الداتاسيت الجديدة ودمج الـ CSV | الأفضل علمياً — تحتفظ بـ 11 baseline |
| **ب. تقليل المقارنة لـ 8 baselines** | أنا أعدّل الجدول 3 والنص ("eleven" → "eight") والـ Discussion |
| **ج. استخدام أرقامهم القديمة** | ❌ **مرفوض** — التقسيم اتغير فالأرقام غير صالحة |

> ملاحظة: الكود **يرفض** يستبدل `selective_scan_fn` بتقريب Conv1d، وده صح علمياً.
> لو استبدلناه هنكون بنقارن architecture مختلف عن الورقة الأصلية.

---

## Preflight على Kaggle (اعمله قبل أي تدريب)

```python
!python test_models.py --include-external
```

المتوقع: يطبع بيئة الكود (torch/CUDA/GPU/packages) + جدول الـ 13 موديل.
**لو أي موديل FAIL → أوقف**، لأن `run_benchmark_v3.py` هيسجّله failed ويكمّل، وهتخسر مكانه في الجدول.

ملاحظات تشغيلية من الفحص:

1. **nnSAM** بينسخ MobileSAM في أول تشغيل. ضفت `EXTERNAL_SEG_MODELS_ROOT` للـ runner
   عشان النسخة تتشارك بين الـ 88 وظيفة بدل ما تتنسخ 88 مرة.
2. **SAM-Med2D** بينزّل 400MB. الـ runner بيحدد `SAMMED2D_CHECKPOINT` في مكان مشترك
   فالتنزيل يحصل مرة واحدة.
3. **UniverSeg** بيتدرب بـ support set من الـ train split لكل seed — ده موجود في الكود
   (`_prepare_universeg_support`) ومش محتاج تدخل.

---

## اكتشاف مهم: UM-Mamba مش الكود الرسمي

الـ docstring جوه الكلاس بيقول حرفياً:

> *"This is a paper-faithful reimplementation/expansion ... not the authors' official source code."*

يعني المقارنة كانت بتخلط بين:
- **كود رسمي**: H-vmunet, VMUNet, BAM-UNet, SAM-Med2D, UniverSeg, MISSFormer, nnSAM, DiffSeg
- **إعادة تنفيذ**: U-Net, UNet++, nnU-Net, **UM-Mamba**

ده كان غير مذكور في الورقة، ومحكم 2 (اللي اقترح مقارنات Mamba) كان هيمسكه فوراً.
**أضفت فقرة "implementation provenance"** في §Comparative Baselines توضّح التمييز
وتأثيره على قراءة النتائج.

> ملاحظة: U-Net/UNet++/nnU-Net إعادة تنفيذ بطبيعتها (مفيش كود رسمي موحّد)،
> فالمشكلة الحقيقية كانت في UM-Mamba لأن الورقة بتقدمه كأحدث baseline.

---

## المصدر الحقيقي لكل موديل (بالدليل من الكود)

| الموديل | كود أصلي؟ | الدليل |
|---|---|---|
| SAM-Med2D | ✅ | بيستخدم OpenGVLab API الرسمي |
| UniverSeg | ✅ | إصدار JJGO الرسمي (v1، والاسم v2 لأسباب تاريخية) |
| VMUNet | ✅ | `git clone` لـ JCruan519/VM-UNet |
| H-vmunet | ✅ | `git clone` لـ wurenkai/H-vmunet |
| MISSFormer | ✅ (port) | `MF_MiT`, `MF_Bridge`, `MF_Decoder` من الريبو الرسمي + جدول `in_out_chan` الرسمي |
| DiffSeg | ✅ | CheneyNine/DiffSeg |
| nnSAM | ⚠️ جزئي | MobileSAM **رسمي** لكن الـ head والـ 2D adaptation **إعادة تنفيذ** |
| BAM-UNet | ❌ | *"implementation extracted from the BAM-UNet comparison code"* + VSSM من VM-UNet |
| UM-Mamba | ❌ | **مفيش كود عام للورقة** (CVIU 2025) |
| U-Net / UNet++ | ❌ (طبيعي) | مفيش نسخة رسمية واحدة — المرجع هو الورقة |
| **nnU-Net** | ❌ **مشكلة** | الكود بيقول: *"deeper (5-stage) plain conv U-Net"* — ده **مش nnU-Net** |

## 🔴 أخطر بند: nnU-Net

الورقة بتوصف في جدول 3 إنه *"self-configuring U-Net"*، لكن اللي اتنفّذ فعلاً هو
**U-Net أعمق 5 مراحل** بـ InstanceNorm و LeakyReLU. ده **مش** nnU-Net (اللي هو
pipeline بيضبط نفسه: patch size، العمق، الـ normalization، الـ ensembling).

محكم متخصص في nnU-Net هيمسكها فوراً، وخصوصاً إنها أقوى baseline في الورقة.

**الخيارات:**

| الخيار | التكلفة | الأثر |
|---|---|---|
| **أ. إعادة تسميته** لـ "nnU-Net-style 2D U-Net" في كل الجداول والنص | 30 دقيقة | صادق، بس بيضعف الادعاء (مش مقارنة مع nnU-Net الحقيقي) |
| **ب. تشغيل nnU-Net الرسمي** (`nnunetv2`) كتجربة منفصلة | 1–2 يوم + GPU | الأقوى علمياً، بيحتاج pipeline كامل منفصل |
| **ج. سيبها زي ما هي** | 0 | ❌ خطر رفض |

**توصيتي:** (أ) دلوقتي — لأن الديدلاين قريب، و(ب) مش واقعي.

## مفيش كود عام لـ UM-Mamba / BAM-UNet

دورت على الاتنين: UM-Mamba (CVIU 2025) و BAM-UNet (ESWA 2026) — **مفيش ريبو عام**.
فإعادة التنفيذ هي الخيار الوحيد، والصح هو **الإفصاح**، وده اللي اتعمل.

## اللي اتعمل في المخطوطة

فقرة "implementation provenance" في §Comparative Baselines بقت **بالأسماء**:
- 6 موديلات من كود المؤلفين (SAM-Med2D, UniverSeg, VMUNet, H-vmunet, MISSFormer, + DiffSeg)
- nnSAM: MobileSAM رسمي + head معاد تنفيذه (مذكور)
- 5 إعادة تنفيذ مع السبب لكل واحد (U-Net, UNet++, nnU-Net, UM-Mamba, BAM-UNet)
- الجملة الأخيرة: *"No entry should be read as a reproduction of its authors' best reported score."*


---

## تحديث 18 نوفمبر — حذف موديلين + تصحيح U-Net/UNet++

### 1. المحذوفان
- **DiffSeg-Med** و **nnSAM** اتحذفوا من الكود نهائياً (13 → 11 كلاس، 4658 → 4088 سطر).
- اتحذف معاهم: الـ registry، `_KNOWN_MODELS`، فرع التدريب الخاص، فرع FLOPs،
  ملفات MobileSAM، وكل ذكر في المخطوطة (الجداول 3–8، النص، والمرجع `ref12`).

### 2. U-Net — كان مقلَّصاً بنسبة 7×

| | قبل | بعد (القانوني) |
|---|---|---|
| المستويات | 4 | **5** |
| القنوات | 48–384 | **64–1024** |
| Params | 4.37M | **31.30M** |

ده كان أخطر بند: المقارنة كانت ضد U-Net أصغر 7 مرات من الورقة الأصلية
(Ronneberger 2015 — 5 مستويات، 64→1024).

### 3. UNet++ — كان 4 مستويات

| | قبل | بعد (القانوني) |
|---|---|---|
| المستويات | 4 | **5** |
| القنوات | 48–384 | **32–512** |
| Params | 5.06M | **9.23M** |
| التوبولوجيا | عُقد ثابتة | **متداخلة تلقائياً** `X^{i,j}` |

(Zhou 2018 — 5 مستويات، base 32، deep supervision على العقد الوسيطة.)

### 4. الموديلات بلا كود عام — تحقق هيكلي

| الموديل | ما تم التحقق منه | ما لا يمكن التحقق منه |
|---|---|---|
| **U-Net** | 5 مستويات، 2×conv لكل مستوى، maxpool 2×2، up-conv، concat، BN | — (تكوين قانوني) |
| **UNet++** | 5 مستويات base 32، توبولوجيا `X^{i,j}`، deep supervision | — (تكوين قانوني) |
| **UM-Mamba** | U-shape، 4 مقاييس، كتل `MVSSBlock`، GELU، 16.42M | عرض القنوات الدقيق، عدد الكتل لكل مستوى، شروط الـ loss (الورقة مدفوعة، لا كود) |
| **BAM-UNet** | هيكل VM-UNet الرسمي `dims=[96,192,384,768]`، `BAMBlock` في كل مرحلة decoder، `BGSF` (boundary-guided skip fusion) | تفاصيل الكتلة الداخلية، أوزان الـ loss الباوندري (لا كود عام) |

**الخلاصة:** U-Net و UNet++ بقوا مطابقين للورقتين. UM-Mamba و BAM-UNet
تطابق **هيكلي** للموصوف، لكن التطابق التفصيلي غير قابل للتحقق بدون كود المؤلفين.
