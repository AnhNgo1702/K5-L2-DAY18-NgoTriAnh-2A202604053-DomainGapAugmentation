# Báo cáo Day 18

Mã số: 2A202604053
Link fork GitHub: https://github.com/AnhNgo1702/K5-L2-DAY18-NgoTriAnh-2A202604053-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU CUDA (device 0 theo tệp kết quả).

## 1. Dữ liệu và rà nhãn

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh mô phỏng CARLA để chọn dữ liệu train và 24 ảnh mô phỏng để đo domain gap. Hai lớp là car và person. Nhãn ảnh thật được rà từ bản gán sơ bộ; nhãn simulator được giữ nguyên. Không dùng test_real để train, lấy màu tham chiếu hoặc cắt vật thể.

Kết quả lệnh labels trên hai XML đã rà:

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | car sau rà | person sau rà |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 132 | 5 | 0 | 6 | 104 | 33 |
| real_train (30 ảnh) | 146 | 1 | 4 | 30 | 138 | 13 |

Trong r024.jpg, hai box person ban đầu bắt đầu ở vùng thân; XML đã rà mở rộng cạnh trên để bao phần đầu. Vùng đầu bị che bằng ô riêng tư nên đây là trường hợp khó xác định ranh giới, cần dựa vào phần cơ thể nhìn thấy và tránh cắt mất đầu. Trong r047.jpg, hai box car ở sát đáy ảnh đã bị xóa; đối chiếu ảnh cho thấy vùng này là nắp ca-pô của xe gắn camera, dễ bị nhận nhầm thành xe cần phát hiện. Cần kiểm tra cả độ sát box lẫn ý nghĩa đối tượng thay vì giữ mọi dự đoán sơ bộ.

Ảnh minh chứng: [nhãn test](results/test_labels.jpg), [nhãn train](results/train_labels.jpg). Thống kê chỉnh sửa không tự chứng minh mọi nhãn đều hoàn hảo; vật xa, nhỏ hoặc bị che vẫn có thể gây bất đồng khi rà.

## 2. Baseline và domain gap

Hai baseline dùng cùng bộ nhãn đã chốt, seed 0, iterations 400, imgsz 480 và freeze 10. real_only dùng 30 ảnh thật; synth_only dùng 448 ảnh synthetic. Cả hai không bật augmentation trong cấu hình.

Domain gap (điểm AP50): 62.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.6 | 63.4 | 37.9 | 86.4 |
| synth_only | 33.4 | 38.0 | 28.7 | 95.5 |

Domain gap tính trên cùng mô hình synth_only là 95.5 − 33.4 = 62.1 điểm AP50. Mô hình này đạt cao trên ảnh mô phỏng nhưng thấp hơn real_only 17.2 điểm trên ảnh thật, cho thấy học từ synthetic đơn thuần chưa chuyển tốt sang miền thật trong thí nghiệm này.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), ảnh r028.jpg có nhiều box đỏ, gồm chiếc xe lớn bị cắt ở mép phải và người đi bộ ở vùng xa. Xe bị cắt, che khuất và nền nhiều bóng cây có thể gây khó; đây là giả thuyết từ ảnh, chưa phải nguyên nhân được kiểm chứng riêng. Ảnh thật có bóng cây, vật thể chồng lấp và kích thước thay đổi mạnh; ảnh CARLA trong batch có bề mặt và ánh sáng mang đặc trưng đồ họa khác. Recall trên ảnh thật của synth_only chỉ 24.8, phù hợp với tình trạng bỏ sót nhiều đối tượng trong ảnh minh chứng.

## 3. Quá trình thử nghiệm

Năm lượt thử giữ iterations 400, imgsz 480, freeze 10 và seed 0. Các lượt thu1–thu4 lấy synthetic cố định theo seed, chưa dùng danh sách loại thủ công. Riêng thu5 áp dụng 19 ID đã lọc thủ công qua synth.exclude và [synth_exclude.txt](experiments/synth_exclude.txt), còn 429 ảnh để chọn. Giữ số lượng 100 synthetic và 30 ảnh thật như thu2; có 3 ảnh synthetic được thay thế, không ảnh nào thuộc danh sách loại còn trong thu5. Không lọc night, rain, fog hoặc số vật thể. Không sửa scripts/augment.py, không tạo bản sao offline.

| Lượt | Giả thuyết và thay đổi | AP50 thật | Quyết định tiếp theo |
|---|---|---:|---|
| thu1 | Thêm 200 synthetic vào 30 ảnh thật để tăng sự đa dạng; không augmentation. | 63.5 | Tăng 12.9 điểm so với real_only; thử giảm lượng synthetic. |
| thu2 | Giảm synthetic từ 200 xuống 100, giữ các mục khác. | 64.1 | Tăng 0.6 điểm so với thu1; dùng làm mốc thử lật ngang. |
| thu3 | Giữ 30 thật + 100 synthetic, thêm fliplr 0.5 để đo augmentation đơn giản. | 63.1 | Giảm 1.0 điểm; chưa thấy lợi ích AP50, tiếp tục thử thêm Mosaic để đo tác động bổ sung. |
| thu4 | Giữ cấu hình thu3, thêm mosaic 0.5 để thử ghép ảnh nâng cao. | 62.8 | Giảm 0.3 điểm so với thu3; không chọn cấu hình kết hợp, giữ thu2. |
| thu5 | Từ thu2, chỉ thêm danh sách loại thủ công để kiểm tra lợi ích của lọc ảnh, giữ 100 synthetic và các tham số train. | 61.8 | Giảm 2.3 điểm so với thu2; giữ thu2 làm cấu hình cuối. |

Từ thu1 sang thu2, AP50 car giữ ở 68.9, person tăng từ 58.0 lên 59.2. Recall tăng từ 52.6 lên 54.7 nhưng precision giảm từ 85.7 xuống 83.3. Giảm lượng synthetic đem lại mức tăng AP50 nhỏ trong lượt chạy này, chưa đủ chứng minh 100 ảnh luôn tốt hơn 200 ảnh.

Trong [thu3_batch.jpg](results/thu3_batch.jpg), ảnh train-s-01-0056.jpg có chữ CARLA bị đảo chiều, minh họa phép lật ngang; box person vẫn bám vùng người đứng trước xe buýt. Xe buýt không có box phù hợp với quy tắc lớp. Ở ô ảnh thật r046.jpg, xe vẫn nhận ra được và box nằm trên xe. Tuy nhiên AP50 thu3 giảm ở cả car và person; recall tăng nhẹ lên 55.5, precision giảm còn 80.9.

Trong [thu4_batch.jpg](results/thu4_batch.jpg), các mảnh cảnh thật và synthetic được ghép cùng nhau; một số đối tượng bị cắt ở mép mảnh ghép. Người và xe trong nhiều ô vẫn nhận ra được, nhưng box sát đường ghép cần chú ý vì phần nhìn thấy và ngữ cảnh bị thay đổi. Đây là kiểm tra ảnh batch, không phải xác nhận toàn bộ ảnh train hoàn hảo. So với thu3, AP50 car tăng từ 67.8 lên 69.9 nhưng person giảm từ 58.5 xuống 55.6. Kết quả không ủng hộ chọn Mosaic theo AP50 trung bình hai lớp. Cột Aug bằng 0 vì không tạo ảnh offline; lật ngang và Mosaic chạy trực tiếp lúc train.

Trong thu5, AP50 car giảm từ 68.9 xuống 65.5, person giảm từ 59.2 xuống 58.0 so với thu2. Recall giảm từ 54.7 xuống 54.0 và precision từ 83.3 xuống 80.4. Danh sách loại đã được áp dụng, nhưng thay ba ảnh chưa giúp tăng chất lượng trong lượt này; chưa thể suy ra lọc thủ công luôn gây hại từ một seed. Trong [thu5_batch.jpg](results/thu5_batch.jpg), người trước xe buýt và xe ở các ô ảnh thật vẫn nhận ra được, box bám vùng vật thể. Ảnh val-s-02-0003.jpg vẫn có sương và người ở xa, cho thấy lọc thủ công không loại toàn bộ cảnh khó. Danh sách ID không lưu lý do loại từng ảnh nên chưa đủ để đánh giá hiệu quả riêng của từng tiêu chí lọc.

## 4. Kết quả và kết luận

Bảng từ python scripts/lab.py compare:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.6 | 63.4 | 37.9 | 53.3 | 72.3 | 86.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.4 | 38.0 | 28.7 | 24.8 | 81.0 | 95.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 64.1 | 68.9 | 59.2 | 54.7 | 83.3 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 63.5 | 68.9 | 58.0 | 52.6 | 85.7 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 63.1 | 67.8 | 58.5 | 55.5 | 80.9 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 62.8 | 69.9 | 55.6 | 56.9 | 79.6 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 61.8 | 65.5 | 58.0 | 54.0 | 80.4 | 100.0 |

Cấu hình đã chọn: thu2 trong [experiments/thu2.json](experiments/thu2.json), dùng 30 ảnh thật + 100 synthetic, không augmentation, seed 0. AP50 thật đạt 64.1, tăng 64.1 − 50.6 = 13.5 điểm so với real_only. Car tăng 5.5 điểm, person tăng 21.3 điểm; precision tăng 11.0 điểm, recall tăng 1.4 điểm. Lợi ích lớn nhất theo AP50 nằm ở lớp person.

Trộn synthetic với ảnh thật có ích hơn chỉ dùng synthetic trong các lượt đã thử. Augmentation đơn giản và nâng cao chưa vượt thu2, nên phép biến đổi phức tạp hơn không bảo đảm chất lượng tăng. AP50 synth đạt 100.0 ở thu2 không đồng nghĩa đã giải quyết ảnh thật: AP50 thật vẫn là 64.1 và recall person chỉ 36.4 ở ngưỡng tin cậy 0.25.

Giới hạn chính là dùng chung 24 ảnh thật để so nhiều cấu hình rồi chọn lượt tốt nhất, nên có nguy cơ lựa chọn quá phù hợp với tập này. Mỗi cấu hình mới chạy một seed; đổi seed có thể đổi cả nhóm synthetic và quá trình tối ưu. Chênh lệch 0.6–1.0 điểm chưa được xác nhận qua nhiều lượt; nhãn cũng còn trường hợp khó. Mức tăng 13.5 điểm chỉ áp dụng cho tập so cấu hình hiện tại, chưa phải kết quả trên tập chấm riêng của Coach. Cần xác nhận trên dữ liệu độc lập và nhiều seed trước khi kết luận về khả năng tổng quát hóa.
