# 🎬 Movie Recommender System (Hệ thống đề xuất phim)

Một ứng dụng web tương tác cung cấp các đề xuất phim cá nhân hóa cho người dùng. Dự án áp dụng nhiều kỹ thuật Machine Learning khác nhau bao gồm Content-Based Filtering và Collaborative Filtering (K-Nearest Neighbors).

## 🌟 Tính năng nổi bật

* **Chế độ Khách (Guest Mode):** * Gợi ý phim tương đồng dựa trên nội dung (Content-Based) sử dụng TF-IDF và Cosine Similarity.
  * Lọc và tìm kiếm phim theo thể loại yêu thích.
  * Hiển thị thông tin chi tiết và poster phim thông qua tích hợp TMDb API.
* **Chế độ Đăng nhập (Logged-in Mode):**
  * Gợi ý phim cá nhân hóa dựa trên lịch sử đánh giá bằng Collaborative Filtering.
  * Đề xuất phim sử dụng thuật toán K-Nearest Neighbors (KNN).
  * Cho phép người dùng đánh giá (rate) phim mới và tự động cập nhật lại ma trận dữ liệu.
  * Xem lại danh sách các phim đã đánh giá.

## 🛠️ Công nghệ sử dụng

* **Ngôn ngữ:** Python
* **Giao diện Web:** Streamlit
* **Xử lý dữ liệu:** Pandas, Numpy
* **Machine Learning:** Scikit-learn (KNN, Cosine Similarity, TF-IDF)
* **Lưu trữ mô hình:** Pickle
* **API Tích hợp:** The Movie Database (TMDb) API

## 📂 Cấu trúc dự án

* `app_final.py`: File mã nguồn chính chạy giao diện Streamlit.
* `*.ipynb` (Dexuatphim, KNN, TF-idf, v.v.): Các file Jupyter Notebook chứa quá trình Phân tích dữ liệu (EDA) và huấn luyện mô hình.
* `*.csv` (tmdb_5000_movies, ratings_cleaned, v.v.): Tập dữ liệu gốc và dữ liệu đã qua làm sạch.
* `*.pkl`: Các file lưu trữ mô hình và ma trận dữ liệu đã huấn luyện để tối ưu thời gian chạy.

## 🚀 Hướng dẫn cài đặt và chạy thử (Local)

**Bước 1: Clone repository về máy**
```bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name
Bước 2: Cài đặt các thư viện cần thiết
Hãy đảm bảo bạn đã cài đặt Python. Sau đó, chạy lệnh sau để cài đặt các thư viện:

Bash
pip install -r requirements.txt
Bước 3: Tải các file Model (Quan trọng)
Do giới hạn dung lượng của GitHub, một số file model lớn (movie_data2.pkl, user_data.pkl, KNN_model.pkl) được lưu trữ trên Google Drive.

Vui lòng tải các file này tại đây: [(https://drive.google.com/drive/folders/1jxs73520D-lRPeSqupo1jOFRUoLyk1pz?hl=vi)]

Đặt các file .pkl vừa tải vào cùng thư mục chứa file app_final.py.

Bước 4: Khởi chạy ứng dụng

Bash
streamlit run app_final.py
🔐 Thông tin Đăng nhập Demo
Để trải nghiệm các tính năng cá nhân hóa, bạn có thể sử dụng tài khoản demo sau:

User ID: 1 (Có thể thay bằng các ID khác từ 1 đến 600)

Password: 123
