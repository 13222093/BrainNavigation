// balok_uji.scad
// Benda uji pengganti phantom: balok 3 tingkat (120 x 80 mm) dengan 9 cekungan
// kerucut 90 derajat. Koordinat PUNCAK kerucut (titik terdalam) = benda_uji.csv.
// Origin di pojok kiri-bawah alas balok, satuan mm.
// Cekungan juga bisa dipakai sebagai tempat kalibrasi pivot.
//
// Setelah dicetak: ukur ulang panjang/lebar/tinggi tingkat dengan jangka sorong.
// Kalau beda > 0,2 mm, koreksi angka di benda_uji.csv.

kedalaman = 2.5;           // kedalaman cekungan dari permukaan
r_atas = kedalaman + 1.0;  // kerucut 90 derajat, dibuat sedikit lebih tinggi dari permukaan

titik = [
  [1, 15, 15, 10], [2, 15, 65, 10], [3, 35, 40, 10],
  [4, 55, 15, 25], [5, 55, 65, 25], [6, 70, 40, 25],
  [7, 90, 15, 40], [8, 90, 65, 40], [9, 105, 40, 40]
];   // [id, x, y, tinggi permukaan]

difference() {
  union() {
    cube([40, 80, 10]);
    translate([40, 0, 0]) cube([40, 80, 25]);
    translate([80, 0, 0]) cube([40, 80, 40]);
  }
  for (p = titik) {
    // kerucut: puncak di (x, y, permukaan - kedalaman)
    translate([p[1], p[2], p[3] - kedalaman])
      cylinder(h = r_atas, r1 = 0, r2 = r_atas, $fn = 48);
    // nomor titik digrafir 0,6 mm di samping cekungan
    translate([p[1], p[2] + 5, p[3] - 0.6])
      linear_extrude(1) text(str(p[0]), size = 5, halign = "center");
  }
}
