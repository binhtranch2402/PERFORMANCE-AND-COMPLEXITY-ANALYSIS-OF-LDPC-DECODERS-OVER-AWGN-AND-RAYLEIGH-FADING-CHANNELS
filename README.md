READ ME
Recommended for Visual Studio Code

Toàn bộ đoạn code cài đặt pyldpc:

python -m venv env

.\env\Scripts\Activate.ps1

pip install numpy scipy matplotlib setuptools pyldpc

pip install pyldpc

pip install scikit-commpy

pip install pandas

(pip install --upgrade pyldpc)


(
Nếu xuất hiện lỗi trong quá trình cài đặt, hãy thử lệnh khác:

pip install --no-build-isolation pyldpc

pip install numpy setup tools matplotlib

pip install setuptools matplotlib
)

Chú thích:
1. Cài đặt numpy và setuptools: mhập lệnh: pip install numpy setuptools matplotlib

2. Cài đặt pyldpc: nhập lệnh: pip install pyldpc

3. Kiểm tra cài đặt thành công: nhập lệnh: python -c "import pyldpc; print('Cài đặt thành công')"

4.Tạo môi trường ảo env, nhập lệnh: python -m venv env
( Đợi khoảng 5–10 giây,
Khi màn hình hiện lại dòng PS ví dụ như C:\Users\ADMIN> mà không báo lỗi đỏ nghĩa là đã tạo
thành công thư mục env ).

5.Kích hoạt môi trường ảo, nhập lệnh: .\env\Scripts\Activate.ps1

6. Cài đặt scikit-commpy cho kênh Rayleigh, QPSK và bộ giải mã Min-Sum: pip install scikit-commpy

7. Cài đặt thư viện pandas để xử lý dữ liệu dạng bảng, phân tích dữ liệu và thao tác với DataFrame: pip install pandas

Chú thích:
 Môi trường "env" nên chọn vào chung thư mục lưu file code

Các bảng theo yêu cầu sẽ hiện lên phần "terminal" khi thực hiện chạy code mô phỏng

Kiểm tra các thư viện đã cài: python -m pip list

Xác nhận môi trường hiện tại hoạt động bình thường: 
python -c "import numpy, scipy, matplotlib, pyldpc; print('Tất cả các thư viện cần thiết đã được tải thành công)"

Các thao tác thực hiện mô phỏng sẽ được lưu vào file tên "pycache" (file ghi nhớ tự động)

Xóa file pycache sẽ xóa toàn bộ lịch sự, có thể tùy ý xóa hoặc restore dữ liệu đã xóa

Tạo file mới sẽ có trạng thái "empty", chưa từng ghi nhận các thao tác thực hiện mô phỏng

Vấn đề về thư mục"script run_all_experiments"
- Không khuyến khích chạy file script run_all_experiments
(
	1. Thời gian để phần mềm thực thi mô phỏng khoảng 15-30 phút hoặc hơn thế nữa
 	tùy thuộc vào cấu hình máy tính/ laptop, phiên bản của phần mềm mô phỏng đang sử dụng.

	2. Quá trình phần mềm thực thi mô phỏng dễ mắc lỗi vì lỗi sai trong đường dẫn giữa các file 
)

- Nên chạy từng file riêng lẽ, step by step từng giai đoạn.
- 
-Outputs: gồm các biểu đồ của kết quả mô phỏng của các giai đoạn, có 2 cách để truy cập:
	a. Đường dẫn file: Microsoft VS Code > outputs


Chú thích: Microsoft VS Code: Nơi đặt nguồn dữ liệu phần mềm Visual Studio Code

	b. Nếu chạy File "script run_all_experiments", outputs nằm trực tiếp trong thư mục cùng tên
	
-Lưu ý: nếu muốn liên kết với những dữ liệu trong file "outputs" với phần mềm mô phỏng, hãy chú ý tên của các hình ảnh.

