import cv2
import mediapipe as mp
import pickle
import copy
import itertools
import time
import subprocess
import webbrowser

class SignLanguageRecognizer:
    def __init__(self, model_path='hand_model.pkl', output_file='output.txt'):
        print("Đang tải mô hình...")
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
            
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.cap = cv2.VideoCapture(0)
        
        self.label_map = {
            0: "R",
            1: "I",
            2: "C",
            3: "K",
            4: "O",
            5: "L",
            6: "SPACE",
            7: "YOUTUBE"
        }
        self.video_url = "https://youtu.be/dQw4w9WgXcQ?si=VJFDtD_vOOjv4Dfv"
        
        self.output_file = output_file

        self.last_save_time = 0.0 
        self.save_cooldown = 3.0
        
        
        with open(self.output_file, 'w', encoding='utf-8') as f:
            f.write("")

        subprocess.Popen(
            ["powershell", "-Command", f"Get-Content {self.output_file} -Wait"],
            creationflags=subprocess.CREATE_NEW_CONSOLE
        )  

    def pre_process_landmark(self, landmark_list):
        temp_landmark_list = copy.deepcopy(landmark_list)
        base_x, base_y = temp_landmark_list[0][0], temp_landmark_list[0][1]
        
        for index, landmark_point in enumerate(temp_landmark_list):
            temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
            temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

        temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
        
        max_value = max(list(map(abs, temp_landmark_list)))
        if max_value == 0: 
            max_value = 1
            
        def normalize_(n):
            return n / max_value

        return list(map(normalize_, temp_landmark_list))

    def process_gesture(self, text):
        current_time = time.time()
        
        if current_time - self.last_save_time >= self.save_cooldown:
            if text == "YOUTUBE":
                print("Đang kích hoạt mở YouTube...")
                webbrowser.open(self.video_url)
                
                with open(self.output_file, 'a', encoding='utf-8') as f:
                    f.write("ME MAY BEO")
            
            else:
                with open(self.output_file, 'a', encoding='utf-8') as f:
                    if text == "SPACE":
                        f.write(" ")
                        print("Đã ghi: [Khoảng trắng]")
                    else:
                        f.write(text)
                        print(f"Đã ghi: {text}")
            
            self.last_save_time = current_time

    def run(self):
        
        while self.cap.isOpened():
            success, img = self.cap.read()
            if not success:
                break

            img = cv2.flip(img, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    image_width, image_height = img.shape[1], img.shape[0]
                    landmark_list = []
                    for _, lm in enumerate(hand_landmarks.landmark):
                        landmark_x = min(int(lm.x * image_width), image_width - 1)
                        landmark_y = min(int(lm.y * image_height), image_height - 1)
                        landmark_list.append([landmark_x, landmark_y])
                        
                    processed_landmarks = self.pre_process_landmark(landmark_list)
                    
                    prediction = self.model.predict([processed_landmarks])
                    predicted_label_id = prediction[0]
                    
                    if predicted_label_id in self.label_map:
                        predicted_text = self.label_map[predicted_label_id]
                        
                        self.process_gesture(predicted_text)

            cv2.imshow('ME MAY BEO', img)
            
            if cv2.waitKey(1) & 0xFF == 27:
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    recognizer = SignLanguageRecognizer()
    recognizer.run()