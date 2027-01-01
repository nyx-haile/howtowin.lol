import { error } from '@sveltejs/kit';
import { getItemReview } from '$lib/game/itemReview';
import type { PageLoad } from './$types';

export const load: PageLoad = ({ params }) => {
	const review = getItemReview(params.reviewId);
	if (!review) throw error(404, `No item review for ${params.reviewId}`);
	return { review };
};
