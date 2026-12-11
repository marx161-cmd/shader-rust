package com.termux.shadereditor.beat;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Paths;

/** The Java original driven exactly like bin/beat-run.rs (same arguments, same output). */
public final class BeatRun {
	public static void main(String[] a) throws Exception {
		ByteBuffer raw = ByteBuffer.wrap(Files.readAllBytes(Paths.get(a[0]))).order(ByteOrder.LITTLE_ENDIAN);
		double rate = Double.parseDouble(a[1]);
		String[] script = a.length > 2 && !a[2].isEmpty() ? a[2].split(",") : new String[0];
		BeatTracker bt = new BeatTracker();
		int n = raw.remaining() / (108 * 4);
		double[] row = new double[108];
		StringBuilder out = new StringBuilder();
		for (int k = 0; k < n; k++) {
			for (int b = 0; b < 108; b++) {
				row[b] = raw.getFloat();
			}
			for (String s : script) {
				String[] e = s.split(":");
				if (Integer.parseInt(e[0]) != k) {
					continue;
				}
				switch (e[1]) {
					case "onset": bt.addOnset(Double.parseDouble(e[2]), Double.parseDouble(e[3])); break;
					case "ref": bt.setReference(Double.parseDouble(e[2]), Double.parseDouble(e[3])); break;
					case "unref": bt.clearReference(); break;
					default: throw new IllegalArgumentException(e[1]);
				}
			}
			double t = k / rate;
			bt.update(row, t, t);
			out.append(String.format(java.util.Locale.ROOT, "%.17e %.17e %.17e %.17e%n", bt.count(), bt.tbeat(), bt.conf(), bt.lastOdf()));
		}
		System.out.print(out);
	}
}
