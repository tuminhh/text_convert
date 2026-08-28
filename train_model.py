import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

class SignLanguageTrainer:
    def __init__(self, data_path='dataset.csv', model_path='hand_model.pkl'):
        self.data_path = data_path
        self.model_path = model_path
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)

    def run_training(self):
        print("Đang đọc file dữ liệu...")
        df = pd.read_csv(self.data_path, header=None)
        
        X = df.iloc[:, 1:].values
        y = df.iloc[:, 0].values

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        print("Đang tiến hành huấn luyện mô hình...")
        self.model.fit(X_train, y_train)

        accuracy = self.model.score(X_test, y_test)
        print(f"-> Độ chính xác của mô hình: {accuracy * 100:.2f}%")

        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Đã lưu mô hình thành công tại: {self.model_path}")

if __name__ == '__main__':
    trainer = SignLanguageTrainer()
    trainer.run_training()