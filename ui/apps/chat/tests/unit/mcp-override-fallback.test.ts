import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ToolSource } from '#lib/enums/index.ts';
import { policyEnabledServerIds } from '#lib/extensions/mcp/tools.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { DatabaseConversation } from '#lib/types/database.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// As in mcp-tools-extension, keep browser-only dependencies out of the node project.
vi.mock('#lib/services/database.service.ts', () => ({ DatabaseService: {} }));
vi.mock('#lib/extensions/mcp/components/contributions/McpToolGroupIdentity.svelte', () => ({
	default: () => {}
}));

/**
 * Regression coverage for MCP servers flipping to disabled after the first
 * message on a fresh chat. Global server availability and per-conversation
 * tool policy are separate inputs; an empty conversation policy must not
 * disable every globally enabled server.
 */
describe('conversation MCP tool policy resolution', () => {
	const previousConfig = settingsStore.config;

	beforeEach(() => {
		settingsStore.config = {
			...previousConfig,
			[SETTINGS_KEYS.ENABLE_MCP]: true,
			[SETTINGS_KEYS.MCP_SERVERS]: JSON.stringify([
				{ enabled: false, id: 'alpha', name: 'Alpha', url: 'https://alpha.example.com/mcp' },
				{ enabled: true, id: 'bravo', name: 'Bravo', url: 'https://bravo.example.com/mcp' }
			])
		};
	});

	afterEach(() => {
		conversationsStore.activeConversation = null;
		settingsStore.config = previousConfig;
	});

	function makeConversation(disabledTools?: string[]): DatabaseConversation {
		return {
			currNode: null,
			disabledTools,
			id: 'conv-1',
			lastModified: 0,
			name: 'Test chat'
		};
	}

	it('uses global server availability when no conversation is active', () => {
		conversationsStore.activeConversation = null;

		expect(policyEnabledServerIds()).toEqual(['bravo']);
	});

	it('preserves globally enabled servers for a new chat with no policy', () => {
		conversationsStore.activeConversation = makeConversation();

		expect(policyEnabledServerIds()).toEqual(['bravo']);
	});

	it('applies an explicit per-chat MCP server disable', () => {
		conversationsStore.activeConversation = makeConversation([
			toolsStore.getGroupKey(ToolSource.MCP, 'bravo')
		]);

		expect(policyEnabledServerIds()).toEqual([]);
	});
});
