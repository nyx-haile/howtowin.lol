import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	plugins: [sveltekit()],
	// Your own game reviews and reports, read by the dev server only (see itemReview.ts, report.ts).
	server: { fs: { allow: ['local-reviews', 'local-reports'] } }
});
