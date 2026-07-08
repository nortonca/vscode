/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the MIT License. See License.txt in the project root for license information.
 *--------------------------------------------------------------------------------------------*/

import { isMacintosh } from '../../../../../base/common/platform.js';
import { ITerminalLogService } from '../../../../../platform/terminal/common/terminal.js';

export type TerminalRendererBackendPreference = 'auto' | 'ghostty' | 'xterm';
export type TerminalRendererBackend = 'ghostty' | 'xterm';

export interface IGhosttyTerminalBridge {
	isAvailable(): boolean;
	version?: string;
}

export interface ITerminalRendererBackendResolution {
	backend: TerminalRendererBackend;
	reason: string;
}

declare global {
	interface Window {
		bioGhosttyTerminalBridge?: IGhosttyTerminalBridge;
	}
}

function getGhosttyBridge(): IGhosttyTerminalBridge | undefined {
	return typeof window === 'undefined' ? undefined : window.bioGhosttyTerminalBridge;
}

export function resolveTerminalRendererBackend(
	preference: TerminalRendererBackendPreference | undefined,
	logService: ITerminalLogService
): ITerminalRendererBackendResolution {
	const requested = preference ?? 'auto';
	if (requested === 'xterm') {
		return { backend: 'xterm', reason: 'explicit-xterm' };
	}

	const bridge = getGhosttyBridge();
	if (isMacintosh && bridge?.isAvailable()) {
		logService.info(`Terminal renderer backend resolved to ghostty${bridge.version ? ` (${bridge.version})` : ''}`);
		return { backend: 'ghostty', reason: 'native-bridge-available' };
	}

	if (requested === 'ghostty') {
		logService.warn('Ghostty terminal renderer was requested, but the native bridge is unavailable. Falling back to xterm.');
	}

	return { backend: 'xterm', reason: isMacintosh ? 'native-bridge-unavailable' : 'unsupported-platform' };
}
