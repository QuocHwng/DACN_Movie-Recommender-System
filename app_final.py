import os
import streamlit as st
import pandas as pd
import requests
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# ------------------- Load dữ liệu -------------------
with open('movie_data2.pkl', 'rb') as file:
    movies_cb, cosine_sim = pickle.load(file)

with open('user_data.pkl', 'rb') as file:
    ratings_matrix, user_similarity_df, ratings_df, movies_df = pickle.load(file)

movies_info_df = pd.read_csv("tmdb_5000_movies.csv")

# #KNN
with open("KNN_model.pkl", "rb") as f:
    model_data = pickle.load(f)
    knn_model = model_data["model"]
    knn_columns = model_data["columns"]
    knn_index = model_data["index"]

train_matrix = ratings_matrix.copy()
train_matrix = train_matrix.reindex(index=knn_index, columns=knn_columns)
# ------------------- Các hàm -------------------

def fetch_poster(movie_id):
    api_key = '645e41f963acc9e8c013ca4756b64816'  # Thay bằng API key của bạn
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"
    data = requests.get(url).json()
    poster_path = data.get('poster_path', '')
    return f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else ""

def get_movie_info(movie_id):
    movie = movies_info_df[movies_info_df['id'] == movie_id]
    if movie.empty:
        return {
            "title": "Không rõ",
            "overview": "Không có mô tả",
            "homepage": None,
            "vote_average": "Không có điểm"
        }
    movie = movie.iloc[0]
    return {
        "title": movie['original_title'],
        "overview": movie['overview'] if pd.notna(movie['overview']) else "Không có mô tả",
        "homepage": movie['homepage'] if pd.notna(movie['homepage']) else None,
        "vote_average": movie['vote_average'] if pd.notna(movie['vote_average']) else "Không có điểm"
    }


def get_recommendations(title):
    idx = movies_cb[movies_cb['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return movies_cb[['title', 'movie_id']].iloc[movie_indices]

def predict_rating(user_id, movie_id):
    if movie_id not in ratings_matrix.columns:
        return 0
    sim_scores = user_similarity_df[user_id]
    movie_ratings = ratings_matrix[movie_id]
    mask = movie_ratings > 0
    weighted_sum = (sim_scores[mask] * movie_ratings[mask]).sum()
    similarity_sum = sim_scores[mask].sum()
    return weighted_sum / similarity_sum if similarity_sum != 0 else 0

def recommend_movies(user_id, n=5):
    user_ratings = ratings_matrix.loc[user_id]
    unseen_movies = user_ratings[user_ratings == 0].index.tolist()
    predictions = [(movie_id, predict_rating(user_id, movie_id)) for movie_id in unseen_movies]
    sorted_predictions = sorted(predictions, key=lambda x: x[1], reverse=True)
    top_movie_ids = [movie_id for movie_id, _ in sorted_predictions[:n]]
    recommended = movies_df[movies_df['movieId'].isin(top_movie_ids)][['movieId', 'title']]
    recommended = recommended.merge(pd.DataFrame(sorted_predictions, columns=['movieId', 'predicted_rating']),
                                    on='movieId').sort_values(by='predicted_rating', ascending=False)
    return recommended

#KNN
def predict_knn(user_id, movie_id):
    if movie_id not in train_matrix.columns or user_id not in train_matrix.index:
        return 3.0
    distances, indices = knn_model.kneighbors(train_matrix.loc[user_id].values.reshape(1, -1), n_neighbors=5)
    sim_users = train_matrix.index[indices.flatten()].tolist()
    ratings_similar_users = ratings_df[(ratings_df['userId'].isin(sim_users)) & (ratings_df['movieId'] == movie_id)]
    if ratings_similar_users.empty:
        return 3.0
    return ratings_similar_users['rating'].mean()

@st.cache_data
def recommend_knn_movies(user_id, n=10):
    # user_rated = ratings_df[ratings_df['userId'] == user_id]['movieId'].tolist()
    # unseen_movies = [m for m in train_matrix.columns if m not in user_rated]
    if user_id in train_matrix.index:
        user_vector = train_matrix.loc[user_id]
        rated_movie_ids = user_vector[user_vector > 0].index.tolist()
    else:
        rated_movie_ids = []

# Lọc ra các phim chưa đánh giá
    unseen_movies = [m for m in train_matrix.columns if m not in rated_movie_ids]
    predictions = [(mid, predict_knn(user_id, mid)) for mid in unseen_movies]
    sorted_predictions = sorted(predictions, key=lambda x: x[1], reverse=True)[:n]
    rec_df = pd.DataFrame(sorted_predictions, columns=['movieId', 'predicted_rating'])
    rec_df = rec_df.merge(movies_df[['movieId', 'title']], on='movieId')
    return rec_df


def recommend_by_genre(genre_name, n=10):
    genre_name = genre_name.title()
    if 'tags' not in movies_cb.columns:
        return pd.DataFrame({'title': ["❌ Chưa có cột 'tags' trong dữ liệu."]})
    filtered = movies_cb[movies_cb['tags'].str.contains(genre_name, case=False, na=False)]
    return filtered[['title', 'movie_id']].head(n)

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_id = None
if 'confirm_logout' not in st.session_state:
    st.session_state.confirm_logout = False

# ------------------- Giao diện Streamlit -------------------
st.set_page_config(page_title="Hệ thống đề xuất phim", layout="wide")
st.title("🎬 Hệ thống đề xuất phim")

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_id = None

menu = st.sidebar.radio("Chế độ:", ["Khách", "Đăng nhập"])


# ---------- ĐĂNG NHẬP ----------
if menu == "Đăng nhập":
    if not st.session_state.logged_in:
        st.subheader("🔐 Đăng nhập để nhận được đề xuất cá nhân")
        user_input = st.text_input("🔑 Nhập userId:", key="user_input")
        password = st.text_input("🔒 Mật khẩu", type="password", key="password_input")

        if st.button("Đăng nhập"):
            if user_input.isdigit() and password == "123":
                user_id = int(user_input)
                if user_id in ratings_df['userId'].unique():
                    st.session_state.logged_in = True
                    st.session_state.user_id = user_id
                    st.success(f"✅ Đăng nhập thành công (User {user_id})")
                    st.rerun()
                else:
                    st.error("❌ UserId không tồn tại.")
            else:
                st.warning("⚠️ Vui lòng nhập đúng userId và mật khẩu.")
    
    else:
        user_id = st.session_state.user_id
        st.sidebar.success(f"👋 Xin chào User {user_id}")
        if st.sidebar.button("Đăng xuất"):
            st.session_state.logged_in = False
            st.session_state.user_id = None
            st.rerun()

        # ---------- GỢI Ý PHIM: CF ----------
        st.subheader("🎯 Đề xuất phim dành riêng cho bạn (Collaborative Filtering)")
        n = st.slider("Số lượng phim đề xuất", 1, 20, 10)
        if st.button("🎯 Đề xuất ngay"):
            results = recommend_movies(user_id, n)
            st.write("📌 Danh sách phim được đề xuất:")
            for _, row in results.iterrows():
                st.write(f"- {row['title']} ")
            

        # ---------- GỢI Ý PHIM: KNN ----------
        st.subheader("🎯 Đề xuất phim cho bạn (KNN)")
        n_knn = st.slider("Số lượng phim đề xuất (KNN)", 1, 20, 10, key="knn_slider")
        if st.button(" Đề xuất KNN", key="knn_button"):
            results_knn = recommend_knn_movies(user_id, n_knn)
            if not results_knn.empty:
                st.write("📌 Danh sách phim được đề xuất (KNN):")
                for idx, row in results_knn.iterrows():
                    st.markdown(f"- **{row['title']}** ")
            else:
                st.warning("Không tìm thấy gợi ý phù hợp bằng KNN.")

        
        
        # ---------- ĐÁNH GIÁ PHIM MỚI ----------
        st.subheader("⭐ Bạn muốn đánh giá phim?")
        all_movies = movies_df.copy()
        selected_title = st.selectbox("Chọn phim để đánh giá (có thể đánh giá lại):", all_movies['title'].values)
        selected_movie_id = all_movies[all_movies['title'] == selected_title]['movieId'].values[0]
        rating_value = st.slider("⭐ Chọn số điểm đánh giá", 0.5, 5.0, step=0.5)

        if st.button("Xác nhận đánh giá"):
            ratings_df = ratings_df[~((ratings_df['userId'] == user_id) & (ratings_df['movieId'] == selected_movie_id))]
            new_rating = pd.DataFrame([{
                "userId": user_id,
                "movieId": selected_movie_id,
                "rating": rating_value,
                "timestamp": 9999999999
            }])

    # Cập nhật ratings_df
            ratings_df = pd.concat([ratings_df, new_rating], ignore_index=True)

    # Cập nhật ratings_matrix
            if selected_movie_id not in ratings_matrix.columns:
                ratings_matrix[selected_movie_id] = 0
            if user_id not in ratings_matrix.index:
                ratings_matrix.loc[user_id] = 0
            ratings_matrix.loc[user_id, selected_movie_id] = rating_value

            train_matrix = ratings_matrix.copy()
            train_matrix = train_matrix.reindex(index=knn_index, columns=knn_columns)
    # Ghi ra CSV (tuỳ chọn)
            ratings_df.to_csv("ratings.csv", index=False)

    # Ghi đè lại file .pkl để lưu vĩnh viễn
            with open('user_data.pkl', 'wb') as f:
                pickle.dump((ratings_matrix, user_similarity_df, ratings_df, movies_df), f)

    # Cập nhật lại danh sách phim đã đánh giá
            rated = ratings_df[ratings_df['userId'] == user_id]
            rated_titles = rated.merge(movies_df, on="movieId")[['title', 'rating']]

            st.success(f"✅ Đã đánh giá {selected_title} với {rating_value} sao!")



# ---------- PHIM ĐÃ XEM ----------
        st.subheader("📽️ Các phim bạn đã đánh giá:")
        rated = ratings_df[ratings_df['userId'] == user_id]
        rated_titles = rated.merge(movies_df, on="movieId")[['title', 'rating']]
        st.dataframe(rated_titles)



# ---------- CHẾ ĐỘ KHÁCH ----------
else:
    st.info("💡 Bạn đang dùng chế độ khách. Hệ thống sẽ đề xuất theo nội dung phim")
    selected_movie = st.selectbox("🎞️ Nhập phim bạn thích:", movies_cb['title'].values)


    if st.button("🔍"):
        recommendations = get_recommendations(selected_movie)
        st.write("Gợi ý phim tương tự:")
        cols = st.columns(5)
        for idx, (_, row) in enumerate(recommendations.iterrows()):
            with cols[idx % 5]:
                st.image(fetch_poster(row['movie_id']), width=120)
                st.caption(row['title'])

                with st.expander("ℹ️ Xem chi tiết"):
                    info = get_movie_info(row['movie_id'])
                    st.write(f"**🎬 Tên phim:** {info['title']}")
                    st.write(f"**📝 Mô tả:** {info['overview']}")
                    st.write(f"**🎯 Điểm trung bình:** {info['vote_average']}")
                    if info['homepage']:
                        st.markdown(f"[🌐 Trang chủ phim]({info['homepage']})", unsafe_allow_html=True)


# --- ĐỀ XUẤT THEO THỂ LOẠI ---
    st.subheader("🎬 Gợi ý phim theo thể loại bạn chọn:")
    genre_map = {
        "Action": "Hành động",
        "Adventure": "Phiêu lưu",
        "Animation": "Hoạt hình",
        "Comedy": "Hài",
        "Crime": "Tội phạm",
        "Documentary": "Tài liệu",
        "Drama": "Chính kịch",
        "Family": "Gia đình",
        "Fantasy": "Giả tưởng",
        "Foreign": "Nước ngoài",
        "History": "Lịch sử",
        "Horror": "Kinh dị",
        "Music": "Âm nhạc",
        "Mystery": "Bí ẩn",
        "Romance": "Lãng mạn",
        "Science Fiction": "Khoa học viễn tưởng",
        "TV Movie": "Phim truyền hình",
        "Thriller": "Giật gân",
        "War": "Chiến tranh",
        "Western": "Miền Tây"
    }
    genre_input = st.selectbox("🎬 Chọn thể loại:", list(genre_map.values()))

    if st.button("🔍🎬"):
        if genre_input:
            # Chuyển đổi từ tiếng Việt về tiếng Anh để query
            genre_english = [k for k, v in genre_map.items() if v == genre_input][0]
            genre_results = recommend_by_genre(genre_english)
            
            if genre_results.empty:
                st.warning("Không tìm thấy phim thuộc thể loại này.")
            else:
                st.write("🎬 Một số phim thuộc thể loại bạn chọn:")
                
                n_cols = 5
                rows = [genre_results[i:i+n_cols] for i in range(0, len(genre_results), n_cols)]
                
                for row_chunk in rows:
                    cols = st.columns(n_cols)
                    for idx, (_, row) in enumerate(row_chunk.iterrows()):
                        with cols[idx]:
                            st.image(fetch_poster(row['movie_id']), width=120)
                            st.caption(row['title'])
                            with st.expander("ℹ️ Xem chi tiết"):
                                info = get_movie_info(row['movie_id'])
                                st.write(f"**Tên phim:** {info['title']}")
                                st.write(f"**⏰ Nội dung:** {info['overview']}")
                                if info['homepage']:
                                    st.markdown(f"[🌐 Trang chủ phim]({info['homepage']})", unsafe_allow_html=True)
        else:
            st.warning("Vui lòng chọn thể loại phim.")
# ------------------- PHIM NGẪU NHIÊN -------------------
    st.subheader("📺 Một số phim có thể bạn quan tâm:")
    random_movies = movies_cb.sample(10)
    cols = st.columns(5)
    for idx, row in enumerate(random_movies.iterrows()):
        with cols[idx % 5]:
            st.image(fetch_poster(row[1]['movie_id']), width=120)
            st.caption(row[1]['title'])




