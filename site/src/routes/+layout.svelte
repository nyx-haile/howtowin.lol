<script>
	import Menu from '$lib/menu.svelte';
	import '$lib/app.css';
</script>

<div class="layout">
	<nav class="sidebar">
		<Menu />
	</nav>
	<div class="content">
		<main>
			<slot />
		</main>
		<footer>
			howtowin.lol isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot
			Games or anyone officially involved in producing or managing League of Legends. League of
			Legends and Riot Games are trademarks or registered trademarks of Riot Games, Inc. League of
			Legends © Riot Games, Inc.
		</footer>
	</div>
</div>

<style>
	.layout {
		display: flex;
		min-height: 100vh;
	}
	.sidebar {
		width: 200px;
		flex-shrink: 0;
		background: var(--bg-surface);
		border-right: 1px solid var(--border);
		padding: 24px 16px;
	}
	.content {
		flex: 1;
		padding: 32px;
		min-width: 0;
	}
	footer {
		max-width: 780px;
		margin-top: 56px;
		border-top: 1px solid var(--border);
		padding-top: 16px;
		color: var(--text-muted);
		font-size: 0.8rem;
	}
	@media (max-width: 640px) {
		.layout {
			flex-direction: column;
		}
		.sidebar {
			width: 100%;
			border-right: none;
			border-bottom: 1px solid var(--border);
			padding: 12px 16px;
		}
		.content {
			padding: 20px 16px;
		}
	}
</style>
