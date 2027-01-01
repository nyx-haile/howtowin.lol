<script lang="ts">
	import { championName } from '../champions';
	import type { ScoreRow } from '../itemReview';
	import type { GameState } from '../replay';
	import type { GameReplay, Side } from '../types';
	import ItemIcon from './ItemIcon.svelte';
	import Portrait from './Portrait.svelte';

	/** What the player could check at the pause: enemies first, then themselves. */
	export let replay: GameReplay;
	export let state: GameState;
	export let rows: ScoreRow[];
	export let team: Side;
	export let playerId: number;

	$: who = new Map(state.champions.map((c) => [c.participant.id, c]));
	$: enemies = rows.filter((r) => who.get(r.id)?.participant.team !== team);
	$: shown = [...enemies, ...rows.filter((r) => r.id === playerId)];
	const top = (list: ScoreRow[], key: 'armor' | 'mr' | 'vamp') =>
		Math.max(...list.map((r) => r[key]));
</script>

<table>
	<thead>
		<tr>
			<th scope="col">Enemies</th>
			<th scope="col">Items bought</th>
			<th scope="col" class="n">Armor</th>
			<th scope="col" class="n">Magic resist</th>
			<th scope="col" class="n">Life steal</th>
		</tr>
	</thead>
	<tbody>
		{#each shown as r (r.id)}
			{@const c = who.get(r.id)}
			{#if c}
				<tr class:me={r.id === playerId}>
					<th scope="row">
						<span class="champ">
							<Portrait
								champion={c.participant.champion}
								patch={replay.patch}
								team={c.participant.team}
								size={28}
							/>
							<span class="name">
								{r.id === playerId ? 'You' : championName(c.participant.champion)}
								<span class="level">level {c.level}</span>
							</span>
						</span>
					</th>
					<td>
						<span class="items">
							{#each r.items as item, i (i)}
								<ItemIcon {item} patch={replay.patch} size={24} named />
							{/each}
						</span>
					</td>
					<td class="n" class:top={r.id !== playerId && r.armor === top(enemies, 'armor')}
						>{r.armor}</td
					>
					<td class="n" class:top={r.id !== playerId && r.mr === top(enemies, 'mr')}>{r.mr}</td>
					<td
						class="n"
						class:top={r.id !== playerId && r.vamp > 0 && r.vamp === top(enemies, 'vamp')}
						>{r.vamp}%</td
					>
				</tr>
			{/if}
		{/each}
	</tbody>
</table>

<style>
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.88rem;
		font-variant-numeric: tabular-nums;
	}
	th {
		text-align: left;
		font-weight: 400;
	}
	thead th {
		color: var(--text-muted);
		font-size: 0.75rem;
		line-height: 1.25;
		padding-bottom: 6px;
		vertical-align: bottom;
	}
	tbody th,
	td {
		padding: 3px 8px 3px 0;
		border-top: 1px solid var(--border);
	}
	.n {
		text-align: right;
		width: 3.6em;
		padding-right: 0;
		color: var(--text-muted);
	}
	thead .n {
		color: var(--text-muted);
	}
	.n.top {
		color: var(--text);
		font-weight: 600;
	}
	.champ {
		display: flex;
		align-items: center;
		gap: 8px;
	}
	.name {
		line-height: 1.2;
	}
	.level {
		display: block;
		color: var(--text-muted);
		font-size: 0.75rem;
	}
	.items {
		display: flex;
		flex-wrap: wrap;
		gap: 3px;
	}
	.me th,
	.me td {
		border-top: 2px solid var(--border);
		padding-top: 7px;
		color: var(--text);
	}
	@media (max-width: 480px) {
		.name {
			font-size: 0.8rem;
		}
		.level {
			font-size: 0.7rem;
		}
		.n {
			width: 3em;
		}
	}
</style>
