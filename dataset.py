import cv2
import mediapipe as mp
import csv
import copy
import itertools

class HandDataCollector:
    def __init__(self, dataset_path='dataset.csv'):
        self.dataset_path = dataset_path
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.cap = cv2.VideoCapture(0)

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

        temp_landmark_list = list(map(normalize_, temp_landmark_list))
        return temp_landmark_list

    def save_to_csv(self, label_id, landmark_list):
        with open(self.dataset_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([label_id, *landmark_list])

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

            cv2.imshow('Sign Language Collector', img)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  
                break
                
            if 48 <= key <= 57: 
                if results.multi_hand_landmarks:
                    label_id = key - 48 
                    
                    image_width, image_height = img.shape[1], img.shape[0]
                    
                    landmark_list = []
                    for _, lm in enumerate(hand_landmarks.landmark):
                        landmark_x = min(int(lm.x * image_width), image_width - 1)
                        landmark_y = min(int(lm.y * image_height), image_height - 1)
                        landmark_list.append([landmark_x, landmark_y])
                        
                    processed_landmarks = self.pre_process_landmark(landmark_list)
                    
                    self.save_to_csv(label_id, processed_landmarks)
                    print(f"Đã lưu khung hình cho Label ID: {label_id}")

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    collector = HandDataCollector()
    collector.run()