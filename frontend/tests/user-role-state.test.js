import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  NEW_USER_DEFAULT_ROLES,
  newUserDialogRoles,
  userRoleValidationError,
} from '../src/user-role-state.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

test('new user dialog defaults to the least-privilege role instead of a write role', () => {
  assert.deepEqual(newUserDialogRoles(), ['read_only'])
  assert.deepEqual([...NEW_USER_DEFAULT_ROLES], ['read_only'])
  assert.equal(newUserDialogRoles().includes('data_preparer'), false)
})

test('new user dialog returns a fresh default list that cannot mutate shared state', () => {
  const roles = newUserDialogRoles()
  roles.push('data_admin')
  assert.deepEqual(newUserDialogRoles(), ['read_only'])
})

test('create user dialog wires the least-privilege default', () => {
  const openUserForm = mainSource.slice(
    mainSource.indexOf('function openUserForm'),
    mainSource.indexOf('async function saveUser'),
  )
  assert.match(openUserForm, /roles: newUserDialogRoles\(\)/)
  assert.doesNotMatch(openUserForm, /data_preparer/)
})

test('role validation preserves the backend requirement of at least one role', () => {
  assert.equal(userRoleValidationError([]), '请选择至少一个角色。')
  assert.equal(userRoleValidationError(null), '请选择至少一个角色。')
  assert.equal(userRoleValidationError(['read_only']), '')
  assert.equal(userRoleValidationError(['data_preparer']), '')
})
