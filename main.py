from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import cv2
import json
from datetime import datetime
from werkzeug.utils import secure_filename
from gad import process_video_demographics, process_image_demographics

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'static/results'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# ROUTES

@app.route('/')
def index():
    return render_template("index.html")  # Directly show the upload interface

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{secure_filename(file.filename)}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        file_ext = filename.rsplit('.', 1)[1].lower()
        is_video = file_ext in {'mp4', 'avi', 'mov'}

        try:
            if is_video:
                output_filename = f"result_{filename.rsplit('.', 1)[0]}.mp4"
                output_path = os.path.join(app.config['RESULTS_FOLDER'], output_filename)

                results = process_video_demographics(
                    filepath,
                    output_path=output_path,
                    frame_interval=5,
                    confidence_threshold=60
                )

                if results:
                    json_filename = f"result_{filename.rsplit('.', 1)[0]}.json"
                    json_path = os.path.join(app.config['RESULTS_FOLDER'], json_filename)
                    with open(json_path, 'w') as f:
                        json.dump(results, f)

                    return jsonify({
                        'status': 'success',
                        'type': 'video',
                        'result_video': f"static/results/{output_filename}",
                        'result_data': json_filename,
                        'analysis': results['overall_analysis']
                    })
                else:
                    return jsonify({'error': 'Video processing failed'}), 500

            else:
                output_filename = f"result_{filename}"
                output_path = os.path.join(app.config['RESULTS_FOLDER'], output_filename)

                analysis, analyzed_image = process_image_demographics(filepath, output_path)

                if analysis and analysis['status'] == 'success':
                    json_filename = f"result_{filename.rsplit('.', 1)[0]}.json"
                    json_path = os.path.join(app.config['RESULTS_FOLDER'], json_filename)
                    with open(json_path, 'w') as f:
                        json.dump(analysis, f)

                    return jsonify({
                        'status': 'success',
                        'type': 'image',
                        'result_image': f"static/results/{output_filename}",
                        'result_data': json_filename,
                        'analysis': analysis
                    })
                else:
                    return jsonify({'error': 'No faces detected'}), 400
        except Exception as e:
            return jsonify({'error': str(e)}), 500
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
    else:
        return jsonify({'error': 'File type not allowed'}), 400

@app.route('/static/results/<filename>')
def serve_result(filename):
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)
