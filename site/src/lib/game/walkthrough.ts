import { championName } from './champions';
import { itemReviews, type ItemReview } from './itemReview';
import { participantById } from './replay';

/**
 * The public walkthrough: two seats from one real game, fixed at build time.
 * It never looks anyone up. Samples carry no player names and no match id.
 */
export interface Sample {
	slug: string;
	champion: string;
	name: string;
	role: string;
	review: ItemReview;
}

const ROLE: Record<string, string> = {
	TOP: 'Top',
	JUNGLE: 'Jungle',
	MIDDLE: 'Mid',
	BOTTOM: 'Bot',
	UTILITY: 'Support'
};

export const samples: Sample[] = itemReviews
	.filter((r) => r.illustrative && r.replay.matchId === 'sample')
	.map((review) => {
		const me = participantById(review.replay, review.playerId)!;
		const name = championName(me.champion);
		return {
			slug: name.toLowerCase().replace(/[^a-z]+/g, '-'),
			champion: me.champion,
			name,
			role: ROLE[me.role] ?? '',
			review
		};
	})
	.sort((a, b) => b.review.moments.length - a.review.moments.length);

export function getSample(slug: string): Sample | undefined {
	return samples.find((s) => s.slug === slug);
}
