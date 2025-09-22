# مشروع تصنيف صور سرطان الجلد باستخدام التعلم العميق (Deep Learning)

هذا المشروع يهدف إلى **تصنيف صور الجلد إلى 9 فئات مختلفة** باستخدام تقنيات التعلم العميق و**التعلم الانتقالي (Transfer Learning)**.  
يتم بناء نماذج متعددة مثل **ResNet50, InceptionV3, EfficientNetB0** مع دعم **أوزان ImageNet** أو تدريب من الصفر، مع معالجة عدم توازن البيانات وعرض تقييم النموذج وواجهة مستخدم لتصنيف الصور بسهولة.

---

## مصدر البيانات

تم استخدام مجموعة بيانات من Kaggle:  
[Multiple Skin Disease Detection and Classification](https://www.kaggle.com/datasets/pritpal2873/multiple-skin-disease-detection-and-classification/data)

- تحتوي على عدة مجلدات، كل مجلد يمثل فئة مختلفة من الجلد.
- استخدمنا 9 فئات للتصنيف.

---

## خطوات المشروع

### 1️⃣ قراءة وتحميل البيانات

- استخدمنا `image_dataset_from_directory` من `tensorflow.keras.utils` لقراءة المجلدات والملفات تلقائيًا.
- تم ضبط حجم الصور إلى **224x224** لتوحيدها.
- تم تقسيم البيانات إلى **تدريب واختبار** فقط.
- تم استخدام **batch size = 64**.

```python
from tensorflow.keras.utils import image_dataset_from_directory

dataset_path = "مسار_البيانات"
image_size = (224, 224)
batch_size = 64

dataset = image_dataset_from_directory(
    dataset_path,
    labels='inferred',
    label_mode='int',
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True,
    seed=42
)
