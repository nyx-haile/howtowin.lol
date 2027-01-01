<script lang="ts">
	import { reports, tierName } from '$lib/report/report';
</script>

<svelte:head>
	<title>Coaching reports — howtowin.lol</title>
	<meta name="robots" content="noindex" />
</svelte:head>

<section>
	<h2>Coaching reports</h2>
	<p>One player's recent ranked games, and the habits that repeat in them.</p>
	<ul>
		{#each reports as { id, report } (id)}
			<li>
				<a href="/report/{id}">
					<strong>{report.player.label}</strong>
					<span>
						{tierName(report.player.tier)}
						{report.player.role_name}, {report.player.games} games{report.illustrative
							? ', made-up sample'
							: ''}
					</span>
					<span>{report.focus[0]?.title ?? 'No habit stands out'}</span>
				</a>
			</li>
		{/each}
	</ul>
</section>

<style>
	section {
		max-width: 680px;
		display: grid;
		gap: 14px;
	}
	p,
	span {
		color: #a5a5b4;
	}
	ul {
		list-style: none;
		display: grid;
		gap: 8px;
	}
	a {
		display: grid;
		padding: 14px 16px;
		border: 1px solid var(--border);
		border-radius: 8px;
		color: var(--text);
	}
	a:hover {
		background: var(--bg-hover);
	}
</style>
