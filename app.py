from flask import Flask, render_template, request, send_from_directory, jsonify, make_response
import os
import change_detection

app = Flask(__name__)

# Папки для загрузки и результатов
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# Убедимся, что папки существуют
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    try:
        # Проверка наличия файлов
        if 'after' not in request.files or 'before' not in request.files:
            return jsonify({'error': 'Ошибка: Не выбраны файлы'}), 400
        
        after_file = request.files['after']
        before_file = request.files['before']
        
        # Проверка, выбраны ли файлы
        if after_file.filename == '' or before_file.filename == '':
            return jsonify({'error': 'Ошибка: Не выбраны файлы'}), 400
        
        # Проверка форматов файлов
        allowed_extensions = {'.jpg', '.jpeg', '.png'}
        after_ext = os.path.splitext(after_file.filename)[1].lower()
        before_ext = os.path.splitext(before_file.filename)[1].lower()
        if after_ext not in allowed_extensions or before_ext not in allowed_extensions:
            return jsonify({'error': 'Ошибка: Поддерживаются только форматы .jpg, .jpeg, .png'}), 400
        
        # Выбор модели
        model_name = request.form.get('model', 'model.pt')
        
        # Сохранение файлов
        after_path = os.path.join(app.config['UPLOAD_FOLDER'], 'after.jpg')
        before_path = os.path.join(app.config['UPLOAD_FOLDER'], 'before.jpg')
        result_path = os.path.join(app.config['RESULT_FOLDER'], 'result.jpg')
        overlay_after_path = os.path.join(app.config['RESULT_FOLDER'], 'overlay_after.jpg')
        overlay_before_path = os.path.join(app.config['RESULT_FOLDER'], 'overlay_before.jpg')
        
        after_file.save(after_path)
        before_file.save(before_path)
        
        # Вызов функции обработки
        change_detection.detect_changes(before_path, after_path, result_path, overlay_after_path, overlay_before_path, model_name)
        
        return render_template('result.html', result_image='results/result.jpg')
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Произошла ошибка: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)