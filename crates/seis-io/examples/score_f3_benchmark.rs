use std::fs;
use std::path::PathBuf;

use seis_io::{BrickedVolume, VolumeStore};

const CLASS_NAMES: [&str; 6] = [
    "0: Upper North Sea",
    "1: Middle North Sea",
    "2: Lower North Sea",
    "3: Rijnland/Chalk",
    "4: Scruff",
    "5: Zechstein Salt",
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: score_f3_benchmark <facies.sbrk> <alaudah_labels.u8>");
        std::process::exit(1);
    }
    let sbrk_path = PathBuf::from(&args[1]);
    let lbl_path = PathBuf::from(&args[2]);

    let vol = BrickedVolume::open(&sbrk_path).expect("open facies sbrk");
    let survey = vol.survey().clone();
    let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
    let labels = fs::read(&lbl_path).expect("read alaudah labels u8");
    assert_eq!(labels.len(), n_il * n_xl * n_z, "label size mismatch");

    // Stream slice-by-slice to keep RAM < 8 MB even on 601x901x255!
    let mut conf = [[0u64; 6]; 6]; // conf[true_c][pred_c]
    let mut total_valid = 0u64;
    for il in 0..n_il {
        let sl = vol.read_slice(seis_core::SliceAxis::Inline, il);
        for xl in 0..n_xl {
            let off_l = (il * n_xl + xl) * n_z;
            for z in 0..n_z {
                let t = labels[off_l + z] as usize;
                let pv = sl.values[z * sl.width + xl];
                if t < 6 && pv.is_finite() && pv >= 0.0 {
                    let p = (pv.round() as usize).min(5);
                    conf[t][p] += 1;
                    total_valid += 1;
                }
            }
        }
    }

    // 1. Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI) — permutation invariant!
    let n = total_valid as f64;
    let mut row_s = [0u64; 6];
    let mut col_s = [0u64; 6];
    for t in 0..6 {
        for p in 0..6 {
            row_s[t] += conf[t][p];
            col_s[p] += conf[t][p];
        }
    }
    let comb2 = |k: u64| -> f64 { (k as f64) * ((k as f64) - 1.0) * 0.5 };
    let sum_ij: f64 = conf.iter().flatten().map(|&c| comb2(c)).sum();
    let sum_a: f64 = row_s.iter().map(|&c| comb2(c)).sum();
    let sum_b: f64 = col_s.iter().map(|&c| comb2(c)).sum();
    let expected = (sum_a * sum_b) / comb2(total_valid).max(1.0);
    let max_idx = 0.5 * (sum_a + sum_b);
    let ari = (sum_ij - expected) / (max_idx - expected).max(1e-12);

    let mut mi = 0.0f64;
    let mut h_t = 0.0f64;
    let mut h_p = 0.0f64;
    for t in 0..6 {
        if row_s[t] > 0 {
            let pt = row_s[t] as f64 / n;
            h_t -= pt * pt.ln();
        }
        if col_s[t] > 0 {
            let pp = col_s[t] as f64 / n;
            h_p -= pp * pp.ln();
        }
        for p in 0..6 {
            if conf[t][p] > 0 {
                let pij = conf[t][p] as f64 / n;
                let pt = row_s[t] as f64 / n;
                let pp = col_s[p] as f64 / n;
                mi += pij * (pij / (pt * pp)).ln();
            }
        }
    }
    let nmi = if h_t + h_p > 1e-12 {
        2.0 * mi / (h_t + h_p)
    } else {
        0.0
    };

    // 2. Exact optimal 1-to-1 permutation matching (6! = 720 permutations!)
    let mut perm = [0usize, 1, 2, 3, 4, 5];
    let mut best_perm = perm;
    let mut best_match = 0u64;
    let mut best_mean_iou = -1.0f64;
    let mut best_iou_perm = perm;

    fn next_perm(a: &mut [usize; 6]) -> bool {
        let mut i = 5;
        while i > 0 && a[i - 1] >= a[i] {
            i -= 1;
        }
        if i == 0 {
            return false;
        }
        let mut j = 5;
        while a[j] <= a[i - 1] {
            j -= 1;
        }
        a.swap(i - 1, j);
        a[i..].reverse();
        true
    }

    loop {
        let mut m = 0u64;
        let mut iou_sum = 0.0f64;
        for t in 0..6 {
            let p = perm[t];
            let inter = conf[t][p];
            let uni = row_s[t] + col_s[p] - inter;
            m += inter;
            iou_sum += if uni > 0 { inter as f64 / uni as f64 } else { 0.0 };
        }
        if m > best_match {
            best_match = m;
            best_perm = perm;
        }
        if iou_sum / 6.0 > best_mean_iou {
            best_mean_iou = iou_sum / 6.0;
            best_iou_perm = perm;
        }
        if !next_perm(&mut perm) {
            break;
        }
    }

    // Also compute purity (many-to-1 cluster -> majority true class accuracy)
    let mut purity_hits = 0u64;
    for p in 0..6 {
        let mut best_t = 0u64;
        for t in 0..6 {
            best_t = best_t.max(conf[t][p]);
        }
        purity_hits += best_t;
    }

    println!("=== UNSUPERVISED 3D SEISMIC FACIES vs ALAUDAH (2019) 6-CLASS GROUND TRUTH ===");
    println!("Volume: {} ({}x{}x{}, {} valid voxels)", sbrk_path.display(), n_il, n_xl, n_z, total_valid);
    println!("Adjusted Rand Index (ARI):       {:.4}", ari);
    println!("Normalized Mutual Info (NMI):    {:.4}", nmi);
    println!("Cluster Purity (majority class): {:.2}%", 100.0 * purity_hits as f64 / n);
    println!("Optimal 1-to-1 Accuracy:         {:.2}% (perm={:?})", 100.0 * best_match as f64 / n, best_perm);
    println!("Best Mean Class IoU (1-to-1):    {:.2}% (perm={:?})", 100.0 * best_mean_iou, best_iou_perm);
    println!("\nPer-Class Breakdown (Optimal Accuracy Assignment):");
    for t in 0..6 {
        let p = best_perm[t];
        let inter = conf[t][p];
        let uni = row_s[t] + col_s[p] - inter;
        let iou = if uni > 0 { 100.0 * inter as f64 / uni as f64 } else { 0.0 };
        let rec = if row_s[t] > 0 { 100.0 * inter as f64 / row_s[t] as f64 } else { 0.0 };
        let prec = if col_s[p] > 0 { 100.0 * inter as f64 / col_s[p] as f64 } else { 0.0 };
        println!("  {:22} <- Cluster {} | Recall={:5.1}% | Prec={:5.1}% | IoU={:5.1}% (true={:7}, pred={:7})",
            CLASS_NAMES[t], p, rec, prec, iou, row_s[t], col_s[p]);
    }
    println!("\nBest-IoU Assignment Per-Class Breakdown:");
    for t in 0..6 {
        let p = best_iou_perm[t];
        let inter = conf[t][p];
        let uni = row_s[t] + col_s[p] - inter;
        let iou = if uni > 0 { 100.0 * inter as f64 / uni as f64 } else { 0.0 };
        let rec = if row_s[t] > 0 { 100.0 * inter as f64 / row_s[t] as f64 } else { 0.0 };
        let prec = if col_s[p] > 0 { 100.0 * inter as f64 / col_s[p] as f64 } else { 0.0 };
        println!("  {:22} <- Cluster {} | Recall={:5.1}% | Prec={:5.1}% | IoU={:5.1}%",
            CLASS_NAMES[t], p, rec, prec, iou);
    }
    println!("\nConfusion Matrix (rows=True 0..5, cols=Pred Cluster 0..5):");
    for t in 0..6 {
        print!("  {:22}:", CLASS_NAMES[t]);
        for p in 0..6 {
            print!(" {:7}", conf[t][p]);
        }
        println!();
    }
}
