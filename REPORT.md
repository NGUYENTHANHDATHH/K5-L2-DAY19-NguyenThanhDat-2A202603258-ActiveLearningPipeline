# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO) cho baseline và mọi vòng train, cấu hình mặc định của lab: 50 epoch, `imgsz` 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ ba đoạn ghi R04, R05, R06: `car` 74, `truck` 15, `pedestrian` 11 (tổng 100 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng gợi ý `al.py init --seed 42`, không sửa tay. Lệnh chia đều theo đoạn ghi nên 20 ảnh trải trên 7 đoạn R01, R02, R03, R07, R08, R09, R10 và cách nhau ít nhất 3 giây trong cùng đoạn. Lý do: tập train đầu tiên cần nhiều bối cảnh (đường phố, ngã tư, bãi đỗ, ngược sáng) thay vì nhiều khung gần giống nhau. Vòng 0 có `car` 32, `truck` 7, `pedestrian` 6 và 4 ảnh không có vật đạt tiêu chí.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm lớp hay quy tắc mới ngoài guideline. Hai quyết định áp dụng nhất quán: (1) xe ở xa cao dưới 16 px thì xóa box gợi ý, không kéo box cao lên cho đủ ngưỡng (`d19_145`, box `car` cao 14 px); (2) khi gợi ý có hai box cùng một vật với hai lớp khác nhau, giữ một box theo bảng car/truck của guideline (`d19_100`, giữ `car`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | --------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |         0 | 0.878 |     0.867 |  0.850 | 0.859 |    0.926 |      0.849 |           0.860 |
| round0   |        20 | 0.780 |     0.823 |  0.790 | 0.806 |    0.927 |      0.498 |           0.916 |
| round1   |        35 | 0.866 |     0.874 |  0.830 | 0.851 |    0.910 |      0.718 |           0.969 |
| round2   |        50 | 0.851 |     0.838 |  0.830 | 0.834 |    0.919 |      0.697 |           0.938 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng   | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân                                                                                                                                           |
| ------ | ---------------------------------: | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| round1 |                            15 / 15 | 55 / 0 / 0 / 0 / 10                       | `d19_060` (độ bất định 0,961, 10 box): ngược sáng, phía trước là xe kéo khung hở cùng pickup, nằm giữa ranh giới car / truck / rơ-moóc. `d19_086` (0,960, 10 box): cảnh đông xe.             |
| round2 |                            15 / 15 | 42 / 0 / 0 / 0 / 7                        | `d19_129` (0,838, 12 box): dãy xe đỗ chồng nhau trong bóng tối ngược sáng, có pickup; model không chắc từng xe và lớp. `d19_057`, `d19_061`: được chọn vì model không ra box nào (điểm 0,5). |

Vòng 3 không làm (tự chọn, không cộng điểm).

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2) có mAP50 0,851, thấp hơn baseline 0,878. `car` gần như ngang (0,919 so với 0,926). `pedestrian` tăng (0,938 so với 0,860). `truck` giảm mạnh (0,697 so với 0,849). Baseline cao một phần vì nhãn test được gợi ý từ chính một model COCO (xem mục 5), nên so sánh này có lợi cho baseline.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Theo các vòng train, `truck` cải thiện nhiều nhất: 0,498 (round0) → 0,718 (round1), nhờ round1 thêm ảnh có xe tải và pickup mà model phân vân. `truck` cũng là lớp kém nhất: test chỉ có 15 box, train chỉ có 14 box `truck` (7 ở round0, 7 ở round1, 0 ở round2), và ranh giới car/truck của guideline (van thân kín, pickup có thùng chuyên dụng) khác cách COCO gộp lớp. Round2 không thêm box `truck` hay `pedestrian` nào nên hai lớp này giảm nhẹ (0,718 → 0,697; 0,969 → 0,938).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Model round2 trên test: `car` TP 68 / FP 13 / FN 6, `truck` TP 9 / FP 3 / FN 6, `pedestrian` TP 6 / FP 0 / FN 5.
  - _Bỏ sót:_ `d19_042`, người đi bộ cạnh biển STOP bên phải (box 11 × 33 px) không được phát hiện. Giả thuyết: người nhỏ, đứng trong bóng cây tối, sát cột biển báo; train chỉ có 8 box `pedestrian`. Cùng kiểu lỗi ở `d19_084` (người 11 × 27 px).
  - _Nhận nhầm:_ `d19_024`, chiếc van trắng thân kín bên trái (nhãn `truck`) bị dự đoán là `car` (conf 0,63), nên vừa là FP `car` vừa là FN `truck`. Giả thuyết: COCO và phần lớn dữ liệu train coi van là xe con; guideline xếp van chở hàng thân kín vào `truck`, model chưa đủ ví dụ để học ranh giới này. Ví dụ khác: `d19_145`, model ra `car` conf 0,86 với box cao 16,6 px đúng chỗ chiếc xe ở xa mà tôi đã xóa vì cao 14 px; đây là lỗi sát ngưỡng 16 px hơn là nhận nhầm vật.
  - Với `pedestrian`: nhận nhầm `N/A (FP = 0)`.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều theo đoạn ghi, có cả ảnh vắng (4/20 ảnh không có vật). Ảnh model chọn đông vật hơn: mỗi ảnh có 4–12 box gợi ý, nhiều cảnh xe đỗ chồng nhau, ngược sáng, xe khó phân lớp (pickup, xe kéo). Trung bình round1 có 3,7 box/ảnh và round2 có 2,8 box/ảnh, so với 2,25 ở vòng 0. Nhược điểm: lựa chọn theo độ bất định dồn vào `car` và ở round2 không còn ảnh có `truck` hay `pedestrian`, nên không giúp lớp hiếm.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 15 `truck` và 11 `pedestrian`, nên một box đúng hoặc sai làm AP50 của lớp đó đổi vài điểm; mức chênh 0,866 → 0,851 giữa round1 và round2 nằm trong mức dao động này, không đủ để kết luận vòng 2 làm model kém đi. Ba đoạn ghi R04–R06 không có trong train nên đo được khả năng tổng quát, nhưng chỉ đại diện cho ba bối cảnh đường. Ngoài ra, nhãn test xuất phát từ gợi ý của YOLO26x COCO: box của baseline COCO dễ khớp IoU hơn và vật COCO bỏ sót có thể còn sót trong nhãn test, nên baseline có thể bị đánh giá cao hơn thực tế.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng sau round2 vì đã đủ các vòng bắt buộc. Nếu có thêm hai giờ: (1) soát lại nhãn test từ đầu không dựa vào gợi ý COCO, đặc biệt van/pickup và người nhỏ; (2) rà kỹ hơn pre-label round1–2 (cả hai vòng không có box nào được chỉnh hoặc thêm, nên có thể đã giữ box lỏng); (3) chạy round3 và thử thêm tiêu chí chọn ảnh ưu tiên lớp hiếm (`truck`, `pedestrian`) bên cạnh độ bất định.
