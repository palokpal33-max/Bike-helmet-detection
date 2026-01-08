from flask import Flask, render_template, request, Response, session, redirect, url_for
import cv2, os, math, cvzone, time
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this to a secure key

app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

yolo_model = YOLO("Weights/best.pt")
class_labels = ['With Helmet', 'Without Helmet']

# Number Plate Detection Model
number_plate_model = YOLO("Weights/numberplate.pt")
number_plate_labels = ['License_Plate']

# Seat Belt Detection Model
seat_belt_model = YOLO("Weights/SeatBelt.pt")
seat_belt_labels = ['With Seat Belt', 'Without Seat Belt']

# Global counters
total_helmets_detected = 0
total_number_plates_detected = 0
total_seat_belts_detected = 0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload_page')
def upload_page():
    return render_template('upload.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    filename = file.filename
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)

    ext = filename.split('.')[-1].lower()

    if ext in ['jpg', 'jpeg', 'png']:
        timestamp = str(int(time.time()))
        result_filename = 'result_' + timestamp + '.jpg'
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        process_image(upload_path, result_path)
        return render_template('upload.html', result_type='image', result_file=result_filename)
    elif ext in ['mp4', 'avi', 'mov']:
        timestamp = str(int(time.time()))
        result_filename = 'result_' + timestamp + '.mp4'
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        process_video(upload_path, result_path)
        return render_template('upload.html', result_type='video', result_file=result_filename)
    else:
        return "Unsupported file type!"

def process_image(input_path, output_path):
    img = cv2.imread(input_path)
    results = yolo_model(img)
    draw_boxes(img, results)
    cv2.imwrite(output_path, img)

def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        success, frame = cap.read()
        if not success:
            break
        results = yolo_model(frame)
        draw_boxes(frame, results)
        out.write(frame)

    cap.release()
    out.release()

def draw_boxes(frame, results):
    global total_helmets_detected
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            cvzone.cornerRect(frame, (x1, y1, w, h))
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            if conf > 0.1:
                cvzone.putTextRect(frame, f'{class_labels[cls]} {conf}',
                                   (x1, y1 - 10), scale=0.8, thickness=1,
                                   colorR=(255, 0, 0))
                total_helmets_detected += 1

# ---- LIVE DETECTION ----
@app.route('/live')
def live():
    return render_template('live.html')

def generate_frames():
    cap = cv2.VideoCapture(0)  # Use webcam
    while True:
        success, frame = cap.read()
        if not success:
            break
        results = yolo_model(frame)
        draw_boxes(frame, results)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact_page():
    return render_template('contact.html')

@app.route('/contact', methods=['POST'])
def contact():
    name = request.form['name']
    email = request.form['email']
    message = request.form['message']
    # Here you can add logic to send email or save to database
    print(f"Contact form submitted: Name: {name}, Email: {email}, Message: {message}")
    return render_template('contact.html', contact_success=True)

# ---- NUMBER PLATE DETECTION ----
@app.route('/number_plate_upload_page')
def number_plate_upload_page():
    return render_template('number_plate_upload.html')

@app.route('/number_plate_upload', methods=['POST'])
def number_plate_upload():
    file = request.files['file']
    filename = file.filename
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)

    ext = filename.split('.')[-1].lower()

    if ext in ['jpg', 'jpeg', 'png']:
        timestamp = str(int(time.time()))
        result_filename = 'result_' + timestamp + '.jpg'
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        process_image_number_plate(upload_path, result_path)
        return render_template('number_plate_upload.html', result_type='image', result_file=result_filename)
    elif ext in ['mp4', 'avi', 'mov']:
        timestamp = str(int(time.time()))
        result_filename = 'result_' + timestamp + '.mp4'
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        process_video_number_plate(upload_path, result_path)
        return render_template('number_plate_upload.html', result_type='video', result_file=result_filename)
    else:
        return "Unsupported file type!"

def process_image_number_plate(input_path, output_path):
    img = cv2.imread(input_path)
    results = number_plate_model(img)
    draw_boxes_number_plate(img, results)
    cv2.imwrite(output_path, img)

def process_video_number_plate(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        success, frame = cap.read()
        if not success:
            break
        results = number_plate_model(frame)
        draw_boxes_number_plate(frame, results)
        out.write(frame)

    cap.release()
    out.release()

def draw_boxes_number_plate(frame, results):
    global total_number_plates_detected
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            cvzone.cornerRect(frame, (x1, y1, w, h))
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            if conf > 0.01:
                cvzone.putTextRect(frame, f'{number_plate_labels[cls]} {conf}',
                                   (x1, y1 - 10), scale=0.8, thickness=1,
                                   colorR=(0, 255, 0))
                total_number_plates_detected += 1

@app.route('/number_plate_live')
def number_plate_live():
    return render_template('number_plate_live.html')

def generate_frames_number_plate():
    cap = cv2.VideoCapture(0)  # Use webcam
    while True:
        success, frame = cap.read()
        if not success:
            break
        results = number_plate_model(frame)
        draw_boxes_number_plate(frame, results)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/number_plate_video_feed')
def number_plate_video_feed():
    return Response(generate_frames_number_plate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ---- SEAT BELT DETECTION ----
@app.route('/seat_belt_upload_page')
def seat_belt_upload_page():
    return render_template('seat_belt_upload.html')

@app.route('/seat_belt_upload', methods=['POST'])
def seat_belt_upload():
    file = request.files['file']
    filename = file.filename
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)

    ext = filename.split('.')[-1].lower()

    if ext in ['jpg', 'jpeg', 'png']:
        timestamp = str(int(time.time()))
        result_filename = 'result_' + timestamp + '.jpg'
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        process_image_seat_belt(upload_path, result_path)
        return render_template('seat_belt_upload.html', result_type='image', result_file=result_filename)

    elif ext in ['mp4', 'avi', 'mov']:
        timestamp = str(int(time.time()))
        result_filename = 'result_' + timestamp + '.mp4'
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        process_video_seat_belt(upload_path, result_path)
        return render_template('seat_belt_upload.html', result_type='video', result_file=result_filename)
    else:
        return "Unsupported file type!"

def process_image_seat_belt(input_path, output_path):
    img = cv2.imread(input_path)
    results = seat_belt_model(img)
    draw_boxes_seat_belt(img, results)
    cv2.imwrite(output_path, img)

def process_video_seat_belt(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        success, frame = cap.read()
        if not success:
            break
        results = seat_belt_model(frame)
        draw_boxes_seat_belt(frame, results)
        out.write(frame)

    cap.release()
    out.release()

def draw_boxes_seat_belt(frame, results):
    global total_seat_belts_detected
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            cvzone.cornerRect(frame, (x1, y1, w, h))
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            if conf > 0.1:
                cvzone.putTextRect(frame, f'{seat_belt_labels[cls]} {conf}',
                                   (x1, y1 - 10), scale=0.8, thickness=1,
                                   colorR=(0, 0, 255))
                total_seat_belts_detected += 1

@app.route('/seat_belt_live')
def seat_belt_live():
    return render_template('seat_belt_live.html')

def generate_frames_seat_belt():
    cap = cv2.VideoCapture(0)  # Use webcam
    while True:
        success, frame = cap.read()
        if not success:
            break
        results = seat_belt_model(frame)
        draw_boxes_seat_belt(frame, results)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/seat_belt_video_feed')
def seat_belt_video_feed():
    return Response(generate_frames_seat_belt(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        # Simple hardcoded credentials (change in production)
        if username == 'admin' and password == 'password':
            session['logged_in'] = True
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error='Invalid credentials')
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    # Get result files
    result_files = []
    results_dir = app.config['RESULT_FOLDER']
    if os.path.exists(results_dir):
        for filename in os.listdir(results_dir):
            if filename.startswith('result_'):
                ext = filename.split('.')[-1].lower()
                if ext in ['jpg', 'jpeg', 'png']:
                    result_files.append({'filename': filename, 'type': 'image'})
                elif ext in ['mp4', 'avi', 'mov']:
                    result_files.append({'filename': filename, 'type': 'video'})
    return render_template('dashboard.html',
                           total_helmets=total_helmets_detected,
                           total_plates=total_number_plates_detected,
                           total_seat_belts=total_seat_belts_detected,
                           result_files=result_files)

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(debug=True)
