# Đánh giá tìm kiếm – OpenCLIP xlm-roberta-base-ViT-B-32 (laion5b_s13b_b90k), fp16

Ảnh chỉ mục: 20 ảnh bộ sưu tập + 4 ảnh cảnh đã ghép và phục hồi từ `noise/`. Thời gian lập chỉ mục (gồm nạp mô hình): 166.12 s.

| Ngôn ngữ | Số câu | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|
| en | 5 | 0.8 | 1.0 | 0.9 |
| vi | 5 | 0.8 | 1.0 | 0.9 |
| ja | 1 | 1.0 | 1.0 | 1.0 |

| Mã | Câu truy vấn | Mong đợi | Hạng | Top-3 (điểm) |
|---|---|---|---|---|
| Q_S01_en | dark cathedral interior with gothic arches | S01_nha_tho_toi | 1 | S01_nha_tho_toi (0.252), c14_street.jpg (0.090), c04_palace.jpg (0.073) |
| Q_S01_vi | bên trong nhà thờ tối với mái vòm gothic | S01_nha_tho_toi | 1 | S01_nha_tho_toi (0.258), c14_street.jpg (0.121), c04_palace.jpg (0.116) |
| Q_S02_en | long palace buildings along a river embankment reflected in the water | S02_song_thanh_pho | 2 | S04_thuyen_buom_ground_truth (0.225), S02_song_thanh_pho (0.198), c04_palace.jpg (0.135) |
| Q_S02_vi | dãy cung điện dài bên bờ sông phản chiếu trên mặt nước | S02_song_thanh_pho | 2 | S04_thuyen_buom_ground_truth (0.228), S02_song_thanh_pho (0.221), S03_cau_da_co (0.167) |
| Q_S03_en | ancient stone aqueduct bridge with arches over a river | S03_cau_da_co | 1 | S03_cau_da_co (0.245), S04_thuyen_buom_ground_truth (0.129), S02_song_thanh_pho (0.089) |
| Q_S03_vi | cây cầu đá cổ nhiều vòm bắc qua sông | S03_cau_da_co | 1 | S03_cau_da_co (0.218), S04_thuyen_buom_ground_truth (0.163), S02_song_thanh_pho (0.141) |
| Q_S04_en | tall sailing ship moored near a fortress with a golden spire | S04_thuyen_buom_ground_truth | 1 | S04_thuyen_buom_ground_truth (0.128), S02_song_thanh_pho (0.100), c14_street.jpg (0.092) |
| Q_S04_vi | thuyền buồm cổ neo gần pháo đài có ngọn tháp vàng | S04_thuyen_buom_ground_truth | 1 | S04_thuyen_buom_ground_truth (0.161), S02_song_thanh_pho (0.141), c04_palace.jpg (0.135) |
| Q_c17_en | a cat | c17_cat.jpg | 1 | c17_cat.jpg (0.238), c10_graffiti.jpg (0.162), c13_dog.jpg (0.151) |
| Q_c16_vi | một tách cà phê | c16_coffee.jpg | 1 | c16_coffee.jpg (0.239), c06_apple.jpg (0.110), c05_orange.jpg (0.104) |
| Q_ERR_empty | `` | – | – | lỗi `empty_query` |
| Q_ERR_space | `   ` | – | – | lỗi `empty_query` |
| Q_lang_ja | 古い石の橋 | S03_cau_da_co | 1 | S03_cau_da_co (0.196), S04_thuyen_buom_ground_truth (0.146), c14_street.jpg (0.141) |
| Q_none | an underwater coral reef with sharks | – | – | S02_song_thanh_pho (0.072), c15_cartoon_fish.jpg (0.069), c12_toy_whale.jpg (0.031) |
