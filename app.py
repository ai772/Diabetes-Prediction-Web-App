from pathlib import Path

from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'diabetes_model.pkl'
model = joblib.load(MODEL_PATH)

VALIDATION_RANGES = {
    'pregnancies': (0, 20, 'عدد مرات الحمل'),
    'glucose': (0, 300, 'مستوى الجلوكوز'),
    'blood_pressure': (0, 150, 'ضغط الدم الانبساطي'),
    'skin_thickness': (0, 100, 'سمك طية الجلد'),
    'insulin': (0, 900, 'مستوى الإنسولين'),
    'bmi': (0, 100, 'مؤشر كتلة الجسم'),
    'dpf': (0, 5, 'دالة التاريخ العائلي'),
    'age': (0, 120, 'العمر'),
}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    features = []

    for field_name, (minimum, maximum, arabic_name) in VALIDATION_RANGES.items():
        raw_value = request.form.get(field_name, '').strip()

        if not raw_value:
            return render_template(
                'index.html',
                error_text=f'يرجى إدخال قيمة في حقل: {arabic_name}.'
            )

        try:
            value = float(raw_value)
        except ValueError:
            return render_template(
                'index.html',
                error_text=f'القيمة المدخلة في حقل «{arabic_name}» غير صالحة.'
            )

        if not np.isfinite(value) or value < minimum or value > maximum:
            return render_template(
                'index.html',
                error_text=(
                    f'قيمة «{arabic_name}» يجب أن تكون بين '
                    f'{minimum:g} و {maximum:g}.'
                )
            )

        features.append(value)

    prediction = model.predict([np.array(features)])

    if prediction[0] == 1:
        output = 'النتيجة: إيجابية (احتمالية وجود سكري - يرجى المتابعة مع الطبيب)'
    else:
        output = 'النتيجة: سلبية (لا توجد مؤشرات إصابة بالسكري)'

    return render_template('index.html', prediction_text=output)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
