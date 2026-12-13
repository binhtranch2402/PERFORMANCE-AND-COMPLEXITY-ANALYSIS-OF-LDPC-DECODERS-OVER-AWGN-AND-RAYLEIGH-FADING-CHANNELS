**Cấu trúc đồ án:**

**Giai đoạn 1: Baseline BP trên AWGN — "Neo" chuẩn để so sánh**

Mục tiêu: Tạo ra một baseline (đường cong BER/FER của BP trên AWGN) đáng tin cậy, được kiểm chứng độc lập, để làm mốc so sánh cho mọi decoder và kênh truyền sau này.



Đầu ra của Giai đoạn 1: Một script mô phỏng duy nhất, có thể gọi pyldpc với tham số đầu vào là Eb/N0. Một đường cong BER (và FER nếu có) của BP trên AWGN, đã được kiểm chứng. 

Xác nhận rằng cơ chế tính LLR và ánh xạ Eb / N0 là chính xác.



Các bước thực hiện \& Lý do:

1. Chọn một cấu hình LDPC chính (ví dụ: mã regular hoặc irregular với block length N vừa phải, rate R xác định).

Lý do: Đề tài yêu cầu không sweep quá nhiều cấu hình. Một cấu hình chính giúp tập trung so sánh thuật toán (BP vs MS vs NMS) thay vì bị nhiễu bởi sự khác biệt giữa các bộ mã. Một block length thứ hai (ví dụ: ngắn hơn hoặc dài hơn) sẽ được thêm vào chỉ để khảo sát xu hướng complexity theo kích thước (như bạn đã nêu), không dùng cho so sánh thuật toán chính.



2\. Mô phỏng chuỗi BPSK → AWGN → LLR → Giải mã BP (dùng pyldpc).

Lý do: Đây là chuỗi cơ bản nhất. Việc dùng đúng công thức LLR cho AWGN( L=2y/o^2) và ánh xạ Eb/N0  chuẩn xác là nền tảng số học cho mọi kết quả sau này. Nếu bước này sai, toàn bộ đồ thị phía sau sẽ lệch.



3\. Kiểm chứng baseline (Verification) — Bước quan trọng nhất.

Lý do: Cần chứng minh rằng đường cong BER của mình là đúng, không phải do một lỗi cài đặt ngẫu nhiên. Có hai cách kiểm chứng:

\-So sánh với đường cong uncoded BPSK lý thuyết: vùng Eb/N0 thấp, BER sau giải mã phải tiệm cận (hoặc thấp hơn) đường Q(căn 2Eb/N0). Nếu đường cong của bạn nằm trên đường lý thuyết ở vùng SNR thấp, có thể gặp lỗi trong việc tạo LLR hoặc ánh xạ năng lượng.

\-So sánh với kết quả tham chiếu: Tái tạo một điểm BER cụ thể từ một bài báo hoặc tài liệu hướng dẫn

(đường cong AWGN cho mã LDPC trong tiêu chuẩn DVB-S2) là cách kiểm chứng đáng tin cậy nhất)



**Giai đoạn 2: Tự cài đặt bộ giải mã — "Chuẩn hóa" giao diện**

Mục tiêu: Xây dựng MS và NMS, đảm bảo chúng hoạt động đúng (hội tụ, syndrome check) và có thể gọi qua cùng một giao diện với BP, 



Đầu ra của Giai đoạn 2: Các hàm/class decode\_BP, decode\_MS, decode\_NMS với cùng chữ ký. 

Đường cong BER của MS và NMS trên AWGN, đặt cạnh baseline BP. 

Xác nhận syndrome check hoạt động và số vòng lặp thực tế được ghi lại.



Các bước thực hiện \& Lý do:

1. Thiết kế một interface chung (ví dụ: một class Decoder với phương thức decode(llr, H, max\_iter)).

Lý do: Nếu mỗi decoder được gọi theo một cách khác nhau, bạn không thể chắc rằng sự khác biệt về BER là do thuật toán, mà có thể do cách truyền tham số, cách khởi tạo, hoặc cách đếm vòng lặp. Một interface chung đảm bảo cùng đầu vào, cùng logic dừng, cùng cách đo đạc.



2\. Cài đặt MS và NMS dựa trên công thức check-node update.

Lý do: Đây là phần cốt lõi của đồ án. 

MS: Thay thế phép tanh/artanh của BP bằng phép lấy min trị tuyệt đối và tích các dấu. 

NMS: Nhân kết quả check node với hệ số α α. Cần khảo sát một vài giá trị α α (ví dụ: 0.6, 0.75, 0.8, 0.9) vì α α tối ưu phụ thuộc vào cấu hình mã và vùng SNR.



3\. Cài đặt Syndrome Check và logic dừng cho cả ba decoder.

Lý do: Đề tài yêu cầu theo dõi “actual number of iterations, không chỉ max iteration”. Cơ chế dừng dựa trên syndrome (Hx^T=0) là cách chuẩn để phát hiện hội tụ thành công. Nếu syndrome bằng 0, dừng và ghi nhận số vòng lặp thực tế; nếu chạm max\_iter mà syndrome khác 0, đó là giải mã thất bại. Việc này phải được áp dụng giống hệt nhau cho BP, MS và NMS.



4\. Kiểm tra chéo MS/NMS với BP trên AWGN.

Lý do: Trước khi chuyển sang Rayleigh, cần xác nhận rằng trên kênh “dễ” nhất (AWGN), MS và NMS hoạt động đúng. Kỳ vọng hợp lý là: NMS tiệm cận BP (chênh lệch nhỏ), còn MS kém hơn rõ rệt ở vùng SNR thấp đến trung bình do hiện tượng overestimate độ lớn LLR. Nếu kết quả không theo xu hướng này, cần kiểm tra lại cài đặt trước khi đi tiếp.



Giai đoạn 3: Kênh Rayleigh fading — "Thay đổi biến số" của bài toán

Mục tiêu: Bổ sung kênh fading phẳng với perfect CSI, điều chỉnh LLR đầu vào, và đảm bảo rằng cùng một bộ mã và cùng các decoder có thể chạy trên kênh thứ hai này.

Đầu ra của Giai đoạn 3:Đường cong BER của BP, MS, NMS trên kênh Rayleigh fading.

Xác nhận rằng chỉ có bước tính LLR thay đổi, còn logic decoder và syndrome check vẫn giữ nguyên.

Dữ liệu sơ bộ về việc α nào hoạt động tốt trên Rayleigh.



Các bước thực hiện \& Lý do:

1. Mô phỏng hệ số fading h= αe^j0 (với α tuân theo phân bố Rayleigh đã chuẩn hóa E\[α] =1)

Lý do: Đây là đặc trưng của kênh. Việc chuẩn hóa  E\[α^2 ]=1 giúp tách biệt ảnh hưởng của suy hao đường truyền trung bình ra khỏi ảnh hưởng của fading, và giữ cho định nghĩa Eb / N0 ​ nhất quán với trường hợp AWGN.



2\. Thay đổi công thức tính LLR từ kênh: Lch = 2ay / σ^2 (với perfect CSI).

Lý do: Đây là toàn bộ khác biệt cốt lõi giữa AWGN và Rayleigh ở mức độ decoder. Hệ số α đóng vai trò như một “trọng số tin cậy”: khi kênh fade sâu ( α nhỏ), LLR bị co lại, phản ánh tín hiệu thu kém tin cậy; khi kênh thuận lợi ( α lớn), LLR được giãn ra. Perfect CSI giả định rằng máy thu biết chính xác a (thông qua ước lượng kênh lý tưởng). Nếu không thay đổi LLR, decoder sẽ “tưởng” rằng tín hiệu vẫn đáng tin như trên AWGN và sẽ thất bại.



3\. Chạy lại toàn bộ pipeline (BP, MS, NMS) với LLR mới. 

Lý do: Mục đích là để thấy rõ tác động của fading lên hiệu năng. Kỳ vọng: tất cả các đường cong BER sẽ dịch sang phải (cần nhiều Eb / N0  hơn để đạt cùng BER) và độ dốc có thể thay đổi. Đây là cơ sở để trả lời yêu cầu “làm rõ sự khác nhau giữa AWGN và Rayleigh fading” trong báo cáo. 



4\. Khảo sát α của NMS trên Rayleigh. 

Lý do: Phân bố LLR đầu vào trên Rayleigh đã thay đổi (có thêm biến ngẫu nhiên a a). Do đó, giá trị α tối ưu trên AWGN có thể không còn tối ưu trên Rayleigh. Việc khảo sát α trên cả hai kênh là cần thiết để trả lời trọn vẹn yêu cầu “so sánh normalization factor” trong Kết quả tối thiểu.



Giai đoạn 4: So sánh và tổng hợp — "Biến dữ liệu thành kết luận"

Mục tiêu: Tạo ra bộ số liệu và đồ thị thống nhất, có đủ độ tin cậy thống kê, để trả lời trực tiếp các câu hỏi về performance-complexity trade-off.

Đầu ra của Giai đoạn 4:

Bộ đồ thị BER/FER đầy đủ cho cả hai kênh, với khoảng tin cậy.

Bảng coding gain tại BER mục tiêu.

Đồ thị average iterations vs SNR và bảng runtime/throughput.

Bảng trade-off tổng hợp, kèm kết luận.

Các bước thực hiện \& Lý do: 

1. Đo BER và FER tại các mức Eb / N0  ​ mục tiêu, đảm bảo đủ số lỗi. 

Lý do: Như đã nêu ở Giai đoạn 1, mỗi điểm dữ liệu phải dựa trên tối thiểu 100 lỗi (frame hoặc bit) để có ý nghĩa thống kê. Báo cáo cần ghi rõ số frame đã mô phỏng và độ bất định (confidence interval) của BER/FER. 

Ví dụ, với 100 lỗi, độ bất định tương đối xấp xỉ 20% ở độ tin cậy 95%. Đây là cơ sở để khẳng định “BER của decoder A thực sự tốt hơn decoder B” thay vì chỉ là nhiễu thống kê.

&#x20;

2\. Tính Coding Gain tại một mức BER mục tiêu (ví dụ: 10^−3  hoặc 10^ −4 ). 

Lý do: Coding gain là mức chênh lệch  Eb / N0  (dB) giữa hệ thống không mã hóa và có mã hóa để đạt cùng một hiệu năng. Chọn một mức BER mục tiêu phù hợp (đủ thấp để có ý nghĩa, nhưng không quá thấp để mô phỏng mất quá nhiều thời gian) và tính gain cho từng decoder, từng kênh. Đây là chỉ số trả lời câu hỏi “mã hóa mang lại bao nhiêu lợi ích thực tế” và “decoder nào khai thác lợi ích đó tốt hơn”. 



3\. Đo Average Actual Iterations và Syndrome Convergence Rate. Lý do: Đây là phần complexity động của bài toán. Average iterations (số vòng lặp trung bình thực tế để hội tụ hoặc chạm max\_iter) phản ánh tốc độ hội tụ thực tế của decoder. Một decoder có chi phí mỗi vòng thấp nhưng hội tụ chậm hơn có thể có tổng chi phí cao hơn. Vẽ average iterations theo SNR và đặt cạnh BER để thấy mối tương quan.



4\. Đo Runtime/frame và Throughput. Lý do: Độ phức tạp lý thuyết chỉ là một nửa câu chuyện. Runtime/frame (thời gian giải mã một frame) phụ thuộc vào cài đặt cụ thể (vector hóa, thư viện nền). Throughput (số frame/giây hoặc bit/giây) chuẩn hóa theo kích thước frame và dễ so sánh hơn. Cần ghi rõ môi trường đo (CPU, RAM, phiên bản thư viện) và đo tại cùng một mức SNR (hoặc vẽ throughput theo SNR) để so sánh công bằng. Xây dựng bảng Performance–Complexity Trade-off. Lý do: Đây là sản phẩm tổng hợp của toàn bộ đồ án. Bảng nên có các cột: Decoder, Kênh, E b / N 0 E b ​ /N 0 ​ tại BER mục tiêu, Coding Gain, Average Iterations, Complexity per Iteration (định tính: cao/trung bình/thấp), và Runtime/frame. Từ bảng này, kết luận “decoder nào phù hợp cho mục tiêu nào” mới có cơ sở. Ví dụ, nếu MS có average iterations cao hơn đáng kể so với BP, thì dù chi phí mỗi vòng thấp, tổng chi phí có thể không thấp hơn — đây chính là loại insight mà bảng trade-off cần làm nổi bật. Xử lý QPSK như phần mở rộng sau cùng. Lý do: Bạn đã xác định đúng: không để QPSK làm chậm việc hoàn tất BPSK và hai kênh. QPSK chỉ nên được thêm vào sau khi toàn bộ pipeline BPSK (Giai đoạn 1–4) đã hoàn chỉnh và có kết quả ổn định. Nếu thời gian cho phép, QPSK có thể được thêm như một kịch bản thứ hai để kiểm tra tính tổng quát của decoder, nhưng nó không phải là điều kiện tiên quyết để hoàn thành đồ án.





**Cách thức gộp file py:**

\# run\_all\_experiments.py

from gd1.thu nghiem giai doan 1 import main as stage1

from gd2.so sanh giai doan 2 import main as stage2

\# from gd3.rayleigh import main as stage3

\# from gd4.alpha\_sweep import main as stage4



if \_\_name\_\_ == "\_\_main\_\_":

&#x20;   stage1()

&#x20;   stage2()

&#x20;   # stage3()

&#x20;   # stage4()

