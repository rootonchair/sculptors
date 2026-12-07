<script lang="ts">
	// Replaces the kit's chart component: drawn at its natural size (a wide diagram scrolls instead of
	// shrinking until it cannot be read), in the colours of the current theme, and redrawn when the theme changes.
	import { onMount } from "svelte";
	import mermaid from "mermaid";

	interface Props {
		code?: string;
		classNames?: string;
	}

	let { code = "", classNames = "" }: Props = $props();
	let container = $state<HTMLDivElement>()!;

	async function draw() {
		const dark = document.documentElement.classList.contains("dark");
		mermaid.initialize({
			startOnLoad: false,
			securityLevel: "strict",
			theme: "base",
			fontFamily: "inherit",
			themeVariables: dark
				? {
						fontSize: "15px",
						background: "#0b0f19",
						primaryColor: "#1e1b4b",
						primaryBorderColor: "#818cf8",
						primaryTextColor: "#e5e7eb",
						lineColor: "#9ca3af",
						textColor: "#e5e7eb",
						classText: "#e5e7eb",
					}
				: {
						fontSize: "15px",
						background: "#ffffff",
						primaryColor: "#eef2ff",
						primaryBorderColor: "#6366f1",
						primaryTextColor: "#111827",
						lineColor: "#6b7280",
						textColor: "#111827",
						classText: "#111827",
					},
			class: { useMaxWidth: false },
			flowchart: { useMaxWidth: false },
		});
		try {
			const id = `mermaid-${Math.random().toString(36).slice(2, 11)}`;
			const { svg } = await mermaid.render(id, decodeURIComponent(atob(code)));
			if (!container) return;
			container.innerHTML = svg;
			// Natural size: mermaid would otherwise scale the drawing to the width of the column.
			const drawn = container.querySelector("svg");
			const box = drawn?.viewBox.baseVal;
			if (drawn && box?.width) {
				drawn.style.maxWidth = "none";
				drawn.setAttribute("width", String(Math.ceil(box.width)));
				drawn.setAttribute("height", String(Math.ceil(box.height)));
			}
		} catch (error) {
			if (container) container.textContent = `Could not draw the diagram: ${error instanceof Error ? error.message : error}`;
		}
	}

	onMount(() => {
		draw();
		const observer = new MutationObserver(draw);
		observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
		return () => observer.disconnect();
	});
</script>

<div bind:this={container} class="mermaid-chart not-prose {classNames}"></div>

<style>
	.mermaid-chart {
		overflow-x: auto;
		margin: 1.5rem 0;
		padding: 1rem;
		border: 1px solid #e5e7eb;
		border-radius: 0.5rem;
	}
	:global(.dark) .mermaid-chart {
		border-color: #1f2937;
	}
	:global(.mermaid-chart svg) {
		display: block;
		margin: 0 auto;
		height: auto;
	}
</style>
