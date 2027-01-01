import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	plugins: [sveltekit()],
	// Your own game reviews, read by the dev server only (see itemReview.ts).
	server: { fs: { allow: ['local-reviews'] } }
});
