<script lang="ts">
	// Layout of the self-hosted site. The stock doc-builder layout renders the bare page and leaves the
	// navigation and the stylesheet to huggingface.co; this one carries both.
	import { onMount, tick } from "svelte";
	import { afterNavigate } from "$app/navigation";
	import { base } from "$app/paths";
	import { page } from "$app/state";
	import toc from "$lib/toc.json";
	import "../app.css";

	interface Chapter {
		title: string;
		local?: string;
		sections?: Chapter[];
	}

	let { children } = $props();
	let dark = $state(false);
	let menuOpen = $state(false);
	let headings: { id: string; text: string; level: number }[] = $state([]);
	let activeHeading = $state("");

	const current = $derived(
		page.url.pathname.slice(base.length).replace(/\.html$/, "").replace(/^\/|\/$/g, "") || "index"
	);
	const href = (local: string) => `${base}/${local === "index" ? "" : local}`;

	function setDark(value: boolean) {
		dark = value;
		document.documentElement.classList.toggle("dark", value);
		try {
			localStorage.setItem("sculptors-docs-theme", value ? "dark" : "light");
		} catch {}
	}

	onMount(() => {
		let saved: string | null = null;
		try {
			saved = localStorage.getItem("sculptors-docs-theme");
		} catch {}
		saved = new URLSearchParams(location.search).get("theme") ?? saved; // ?theme=light or ?theme=dark
		setDark(saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches);

		const onScroll = () => {
			let active = "";
			for (const h of headings) {
				const el = document.getElementById(h.id);
				if (el && el.getBoundingClientRect().top < 120) active = h.id;
			}
			activeHeading = active;
		};
		window.addEventListener("scroll", onScroll, { passive: true });
		return () => window.removeEventListener("scroll", onScroll);
	});

	// highlight.js marks keywords, strings, numbers and comments in Python and leaves the rest plain. This adds the
	// calls, the attributes and the keyword arguments, in the text that lies outside its own spans.
	const CODE_TOKENS = /([A-Za-z_]\w*)(?=\()|(?<=\.)([A-Za-z_]\w*)|([A-Za-z_]\w*)(?==[^=])/g;

	function enrichCode() {
		for (const pre of document.querySelectorAll("article pre:not([data-enriched])")) {
			pre.setAttribute("data-enriched", "");
			const first = (pre.textContent ?? "").trimStart();
			if (/^(\$|pip |python |doc-builder |sculptors |git |hf |├|[\w.-]+\/$)/m.test(first.split("\n")[0])) continue; // a shell or a tree
			for (const node of Array.from(pre.childNodes)) {
				if (node.nodeType !== Node.TEXT_NODE || !node.textContent) continue;
				const text = node.textContent;
				const parts = document.createDocumentFragment();
				let last = 0;
				for (const match of text.matchAll(CODE_TOKENS)) {
					const span = document.createElement("span");
					span.className = match[1] ? "tok-call" : match[2] ? "tok-attr" : "tok-param";
					span.textContent = match[0];
					parts.append(text.slice(last, match.index), span);
					last = match.index! + match[0].length;
				}
				if (last) {
					parts.append(text.slice(last));
					node.replaceWith(parts);
				}
			}
		}
	}

	afterNavigate(async () => {
		menuOpen = false;
		await tick();
		enrichCode();
		headings = Array.from(document.querySelectorAll("article h2, article h3"))
			.map((el) => ({
				id: el.querySelector("a.header-link")?.id ?? "",
				text: (el.textContent ?? "").trim(),
				level: el.tagName === "H2" ? 2 : 3,
			}))
			.filter((h) => h.id);
	});
</script>

{#snippet chapters(items: Chapter[], depth: number)}
	{#each items as item}
		{#if item.local}
			<a
				href={href(item.local)}
				class="block rounded-md px-3 py-1 text-[0.9rem] leading-6 {current === item.local
					? 'bg-indigo-50 font-medium text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300'
					: 'text-gray-600 hover:bg-gray-100 hover:text-black dark:text-gray-400 dark:hover:bg-gray-900 dark:hover:text-gray-100'}"
				>{item.title}</a
			>
		{:else}
			<div
				class="px-3 pb-1 font-semibold text-gray-900 dark:text-gray-100 {depth
					? 'pt-3 text-xs uppercase tracking-wide opacity-70'
					: 'pt-5 text-sm'}"
			>
				{item.title}
			</div>
		{/if}
		{#if item.sections}
			{@render chapters(item.sections, depth + 1)}
		{/if}
	{/each}
{/snippet}

<div class="min-h-screen bg-white text-gray-700 dark:bg-gray-950 dark:text-gray-300">
	<header
		class="sticky top-0 z-20 flex h-14 items-center gap-3 border-b border-gray-200 bg-white/90 px-4 backdrop-blur dark:border-gray-800 dark:bg-gray-950/90"
	>
		<button
			class="rounded-md border border-gray-200 px-2 py-1 text-sm md:hidden dark:border-gray-800"
			aria-label="Toggle navigation"
			onclick={() => (menuOpen = !menuOpen)}>Menu</button
		>
		<a href={href("index")} class="text-lg font-semibold tracking-tight text-gray-900 dark:text-white"
			>sculptors</a
		>
		<span class="hidden text-sm text-gray-500 sm:inline">documentation</span>
		<div class="grow"></div>
		<button
			class="rounded-md border border-gray-200 px-2.5 py-1 text-sm text-gray-600 hover:bg-gray-100 dark:border-gray-800 dark:text-gray-300 dark:hover:bg-gray-900"
			aria-label="Switch between light and dark"
			onclick={() => setDark(!dark)}>{dark ? "Light" : "Dark"}</button
		>
	</header>

	<div class="mx-auto flex max-w-[1500px]">
		<nav
			aria-label="Documentation"
			class="{menuOpen
				? 'block'
				: 'hidden'} fixed inset-x-0 top-14 z-10 h-[calc(100vh-3.5rem)] shrink-0 overflow-y-auto border-r border-gray-200 bg-white px-2 pb-10 md:sticky md:block md:w-[280px] dark:border-gray-800 dark:bg-gray-950"
		>
			{@render chapters(toc as Chapter[], 0)}
		</nav>

		<main class="min-w-0 grow px-5 pt-8 pb-24 md:px-10">
			<article class="prose prose-doc dark:prose-light relative mx-auto max-w-4xl break-words">
				{@render children?.()}
			</article>
		</main>

		<aside
			class="sticky top-14 hidden h-[calc(100vh-3.5rem)] w-[250px] shrink-0 overflow-y-auto px-4 pt-8 pb-10 xl:block"
		>
			{#if headings.length}
				<div class="pb-2 text-xs font-semibold uppercase tracking-wide text-gray-500">On this page</div>
				{#each headings as h}
					<a
						href="#{h.id}"
						class="block border-l py-1 text-sm leading-5 {h.level === 3 ? 'pl-6' : 'pl-3'} {activeHeading ===
						h.id
							? 'border-indigo-500 text-indigo-700 dark:text-indigo-300'
							: 'border-gray-200 text-gray-500 hover:text-black dark:border-gray-800 dark:hover:text-gray-100'}"
						>{h.text}</a
					>
				{/each}
			{/if}
		</aside>
	</div>
</div>
