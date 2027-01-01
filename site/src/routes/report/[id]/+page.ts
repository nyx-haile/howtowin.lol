import { error } from '@sveltejs/kit';
import { getReport } from '$lib/report/report';
import type { PageLoad } from './$types';

export const load: PageLoad = ({ params }) => {
	const report = getReport(params.id);
	if (!report) throw error(404, 'No report here');
	return { report };
};
