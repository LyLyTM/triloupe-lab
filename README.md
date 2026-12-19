# triloupe-lab — Định danh phân cấp & phát hiện loài chưa mô tả (mô phỏng đồ chơi)

Mô phỏng thu nhỏ cơ chế của **TriLoupe** (arXiv:2612.29210, nộp 17/12/2026):
một mẫu vật (ảnh, DNA, hoặc cả hai) phải được đặt lên đường phân loại
họ → chi → loài, dừng ở bậc cụ thể nhất mà bằng chứng đỡ được. Loài đã biết
kết thúc ở loài; loài chưa mô tả (bị giữ lại khỏi thư viện tham chiếu) kết
thúc ở tổ tiên đã biết gần nhất. Đây là mô phỏng tổng hợp bằng numpy thuần —
không dùng dữ liệu BIOSCAN, không có LLM/agent thật; mục đích là kiểm chứng
các cơ chế: cổng theo bậc, hợp nhất đa phương thức, thu thập bằng chứng
tiến triển, và tự cải thiện harness trên tập tiến hóa nhỏ.

## Mô hình thế giới

- Cây phân loại 8 họ × 6 chi × 8 loài = 384 loài; 20% loài bị giữ lại làm
  loài chưa mô tả (vẫn giữ ít nhất một loài đã biết mỗi chi khi có thể).
- Prototype loài = tâm họ + lệch chi + lệch loài, riêng cho từng phương
  thức: lệch loài của ảnh nhỏ (anh em ruột trông giống nhau), của DNA lớn
  (barcode tách loài tốt). Truy vấn = prototype + nhiễu Gaussian.
- Thư viện có 5 mẫu tham chiếu/loài đã biết. Điểm loài là log-likelihood
  Gaussian so với trung bình tham chiếu (gộp đa tham chiếu), mẫu gần nhất
  (kNN), hoặc trung bình 2 mẫu gần nhất. Điểm chi/họ gộp các con bằng
  logsumexp — đây là bằng chứng "văn bản phân loại"/cấu trúc cây.
- Hiệu chuẩn: Seen Acc luôn-trả-lời-loài ≈ 0,86 (ảnh) / 0,93 (DNA) /
  0,99 (cả hai); AUC nhận diện loài mới ≈ 0,83 / 0,92 / 0,97.

## Chính sách so sánh

- **Flat (MSP/kNN)**: chấp nhận loài điểm cao nhất nếu vượt ngưỡng, ngược
  lại từ chối không đặt vị trí (chỉ được điểm DA).
- **Climbing (HSC)**: leo cây khi posterior của con tốt nhất vượt ngưỡng.
- **Gates (kiểu công cụ đã tiến hóa của bài báo)**: cổng loài gồm điểm tuyệt
  đối (mới lạ) + posterior trong chi; cổng chi gồm posterior trong họ.
- **Progressive**: xem ảnh trước, chỉ "mua" DNA khi điểm ảnh nằm trong dải
  không chắc chắn.
- **Harness evolution**: mỗi vòng đề xuất một bản sửa (trọng số hợp nhất +
  ngưỡng cổng) từ một nút cha trong đồ thị lịch sử, chấm trên tập tiến hóa
  (mặc định 198 truy vấn như bài báo), giữ mọi phiên bản kể cả bản tệ hơn,
  cuối cùng chọn bản J cao nhất trên tập tiến hóa.

## Thước đo (theo bài báo, rút còn 3 bậc)

Seen Acc (độ chính xác loài trên truy vấn loài đã biết), DA (tỉ lệ truy vấn
phát hiện không bị gán loài), EH Acc (đường dự đoán khớp đúng đường thật),
HPA theo bậc (đặt đúng tới bậc đó và không gán loài), DS = trung bình của
DA, EH, HPA_họ, HPA_chi, và **J = trung bình điều hòa của Seen Acc và DS**.

## Phát hiện chính (benchmark 15 bảng, 3 seed, ~43 giây)

1. **Từ chối phẳng có trần cứng**: flat tốt nhất J ≈ 0,37 kể cả khi ngưỡng
   được chỉnh oracle ngay trên tập test, vì không đặt vị trí thì DS tối đa
   0,25. Gates đạt J = 0,910 (cả hai phương thức), climbing oracle-tuned
   0,832. Đặt đúng bậc quan trọng hơn từ chối đúng.
2. **Posterior leo cây quá tự tin với loài mới**: climbing τ=0,5 cho
   DA = 0,11 (gần như luôn leo tới loài); τ=0,9 mới cứu được J = 0,762.
   Cổng điểm tuyệt đối (mới lạ) là thứ posterior tương đối không thay được.
3. **Cây phân loại sai phá phát hiện, không phá định danh**: xáo trộn nhãn
   chi (văn bản phân loại sai) giữ Seen = 0,911 nhưng EH sụp 0,908 → 0,008,
   J 0,910 → 0,403. Bằng chứng cây là để *đặt vị trí*, không phải để nhận diện.
4. **Tiến hóa harness hoạt động nhưng ồn**: harness khởi tạo J = 0,797 →
   8 vòng trên 198 truy vấn tiến hóa J = 0,869, 24 vòng J = 0,883; chọn cha
   theo nút tốt nhất trong lịch sử (0,883) thắng chuỗi tham lam lấy nút cuối
   (0,830). Khoảng cách điểm tiến hóa − điểm test +0,01…+0,03 (chọn bản
   tốt nhất trên tập nhỏ có lạc quan nhẹ); tập tiến hóa 66 truy vấn cho
   điểm test cao bất thường ở các seed này — đừng tin một lần chạy.
5. **Thu thập tiến triển tiết kiệm DNA**: chỉ mua DNA cho 49% truy vấn
   (dải điểm ảnh không chắc chắn) đạt J = 0,825 so với 0,910 mua tất cả và
   0,669 chỉ ảnh; mua 75% đạt 0,879.
6. **Gộp đa tham chiếu thắng mẫu gần nhất rõ rệt**: ảnh, 5 tham chiếu/loài,
   J = 0,669 (trung bình) so với 0,369 (mẫu gần nhất) và 0,430 (2 mẫu gần
   nhất) — lưu ý thang điểm của các cách gộp khác nhau nên ngưỡng cố định
   phạt cách gộp max; kết luận chắc chắn là ở Seen Acc và DA cùng chiều.
7. **Giữ lại cả chi là ca khó nhất cho EH**: khi cả chi bị giữ lại (đường
   thật dừng ở họ), DA = 1,000 nhưng EH ≈ 0,01 — cổng chi vẫn đặt vào một
   chi anh em vì posterior trong họ vẫn cao; không có tín hiệu nào trong
   mô hình này bảo "dừng ở họ". DS ≈ 0,50 dù từ chối loài hoàn hảo.
8. **Loài ẩn (cryptic) và barcode dùng chung**: 50% loài mù ảnh làm J ảnh
   0,669 → 0,413, hợp nhất cứu lên 0,832; 50% barcode dùng chung làm J DNA
   0,800 → 0,498, hợp nhất 0,773; cả hai cùng mù 50% thì hợp nhất chỉ còn
   0,569. Phương thức còn lại cứu được một phần, không cứu hết.
9. **Điểm mới lạ**: điểm loài cao nhất AUC = 0,973 thắng margin
   top1−top2 (0,910) và softmax max-prob (0,916); energy/logsumexp 0,970.
10. **Chơi xấu thước đo bị J chặn**: luôn trả lời chi cho DS = 0,998 nhưng
    J = 0 (Seen = 0); luôn loài Seen = 0,988, DS = 0, J = 0. Trung bình
    cộng sẽ xếp cả hai ≈ 0,49 — trung bình điều hòa là lựa chọn đúng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 benchmarks/bench_triloupe.py    # 15 bảng, ~43 giây
```

## Giới hạn

Prototype Gaussian đẳng hướng, không có đặc trưng học được, không có truy
xuất top-k ứng viên, không có mô hình quyết định cặp ứng viên (Jev), và
"tự cải thiện" ở đây là tìm kiếm ngẫu nhiên trên 5 tham số cổng chứ không
phải LLM sửa công cụ/skill. Số liệu chỉ nói về cơ chế trong thế giới đồ
chơi này.

## English summary

Toy numpy simulation of TriLoupe-style (arXiv:2612.29210) hierarchical
taxonomic identification and discovery: a synthetic family/genus/species
tree with withheld undescribed species, Gaussian image/DNA evidence,
per-rank gates, progressive DNA acquisition, and harness self-improvement
on a 198-query evolution set, scored by the paper's DA/EH/HPA/DS and
harmonic joint score J. Flat rejection caps at J≈0.37 even oracle-tuned;
per-rank gates reach 0.910; a shuffled taxonomy tree leaves Seen accuracy
unchanged but collapses exact-hierarchy accuracy 0.908→0.008; evolution
lifts J 0.797→0.883 and history-best parent selection beats greedy-last.
