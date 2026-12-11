import js from '@eslint/js'
import hooks from 'eslint-plugin-react-hooks'
import { defineConfig } from 'eslint/config'
import ts from 'typescript-eslint'

export default defineConfig(
  { ignores: ['dist', 'public', 'test-results', 'playwright-report'] },
  js.configs.recommended,
  ts.configs.strict,
  hooks.configs.flat.recommended,
)
