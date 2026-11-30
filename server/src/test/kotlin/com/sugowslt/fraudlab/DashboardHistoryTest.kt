package com.sugowslt.fraudlab

import com.sugowslt.fraudlab.fiveclass.CardFiveClassAnalysisRepository
import java.math.BigDecimal
import java.security.MessageDigest
import java.time.LocalDate
import java.time.LocalDateTime
import java.util.HexFormat
import java.util.UUID
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.springframework.core.io.ClassPathResource
import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.jdbc.datasource.DriverManagerDataSource
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator
import org.springframework.web.server.ResponseStatusException
import tools.jackson.databind.json.JsonMapper

class DashboardHistoryTest {
    private val mapper = JsonMapper.builder().build()
    private val source = DriverManagerDataSource("jdbc:h2:mem:dashboard_${UUID.randomUUID()};DB_CLOSE_DELAY=-1", "sa", "")
    private val jdbc = JdbcTemplate(source)
    private val decisions = BankDecisionRepository(jdbc)
    private val contextual = BankContextualEventRepository(jdbc, decisions)
    private val controller = DashboardHistoryController(DashboardHistoryRepository(jdbc, mapper, contextual))

    init {
        ResourceDatabasePopulator(ClassPathResource("schema.sql")).execute(source)
    }

    @Test
    fun `one page scope counts each completed user decision once`() {
        enableCard()
        val card = saveCard(LocalDate.of(2024, 5, 2), "COMPLETED", threshold = 0.3)
        val bank = saveBank(LocalDate.of(2024, 5, 3))
        saveCard(LocalDate.of(2024, 5, 4), "UNCERTAIN", threshold = 0.3)
        saveCard(LocalDate.of(2024, 5, 5), "COMPLETED", threshold = null)
        decisions.save(BigDecimal.TEN, 3, "0", "1", 0.8, true, 0.5, "four-field-bank")

        val first = controller.list(null, null, 0, 1)
        val second = controller.list(null, null, 1, 1)
        assertEquals(listOf(bank), first.items.map { it.id })
        assertEquals(listOf(card), second.items.map { it.id })
        assertEquals(2, first.totalCount)
        assertEquals(1, first.alertCount)
        assertEquals(first.totalCount, second.totalCount)
        assertEquals(first.alertCount, second.alertCount)
        assertTrue(controller.list(null, null, 2, 1).items.isEmpty())
        assertEquals(listOf(card), controller.list(null, "true", 0, 10).items.map { it.id })
        assertEquals(listOf(bank), controller.list(null, "false", 0, 10).items.map { it.id })
        assertEquals(0, controller.list("bank", "true", 0, 10).totalCount)
        assertEquals(1, controller.list("card", null, 0, 10).totalCount)
    }

    @Test
    fun `details preserve retained scores and the precision of each saved time`() {
        enableCard()
        val card = saveCard(LocalDate.of(2024, 5, 2), "COMPLETED", threshold = 0.75)
        val bank = saveBank(LocalDate.of(2026, 5, 2))
        jdbc.execute("ALTER TABLE bank_contextual_event ADD COLUMN IF NOT EXISTS display_occurred_at TIMESTAMP")
        jdbc.execute("ALTER TABLE bank_contextual_event ADD COLUMN IF NOT EXISTS display_name VARCHAR(80)")
        jdbc.update(
            "UPDATE bank_contextual_event SET display_occurred_at = ?, display_name = ? WHERE decision_id = ?",
            LocalDateTime.of(2026, 5, 2, 15, 47, 12), "시연 수취처", bank,
        )

        val cardDetail = controller.detail("card", card)
        assertEquals("hour", cardDetail.timePrecision)
        assertEquals("2024-05-02T14:00:00", cardDetail.occurredAt)
        assertEquals("12000.25", cardDetail.amount)
        assertNull(cardDetail.displayName)
        assertEquals(0.5, cardDetail.score)
        assertEquals(0.75, cardDetail.threshold)
        assertEquals("stored-card-policy", cardDetail.policyVersion)
        assertEquals(3L, cardDetail.historyCount)
        assertEquals(2L, cardDetail.cardHistoryCount)
        assertFalse(cardDetail.alert)

        val bankDetail = controller.detail("bank", bank)
        assertEquals("exact", bankDetail.timePrecision)
        assertEquals("2026-05-02T15:47:12", bankDetail.occurredAt)
        assertEquals("시연 수취처", bankDetail.displayName)
        assertEquals("2026-02-01", bankDetail.historyWindowStart)
        assertEquals(0.4, bankDetail.score)
        assertEquals(0.6, bankDetail.threshold)
        assertNull(bankDetail.policyVersion)
        assertEquals(0L, bankDetail.senderLifetimeCount)
        assertEquals(2, bankDetail.limitations.size)
        assertFalse(bankDetail.alert)
        val json = mapper.writeValueAsString(bankDetail)
        for (privateValue in listOf("private-source", "private-destination", "private-institution")) {
            assertFalse(json.contains(privateValue))
        }
    }

    @Test
    fun `missing card table is an empty scope and invalid filters have client errors`() {
        val bank = saveBank(LocalDate.of(2024, 5, 2))
        val page = controller.list(null, null, 0, 10)
        assertEquals(1, page.totalCount)
        assertEquals("three_hour", page.items.single().timePrecision)
        assertNull(page.items.single().displayName)
        assertEquals(400, assertThrows(ResponseStatusException::class.java) {
            controller.list(null, "unknown", 0, 10)
        }.statusCode.value())
        assertEquals(404, assertThrows(ResponseStatusException::class.java) {
            controller.detail("card", bank)
        }.statusCode.value())
    }

    @Test
    fun `database pagination merges new projections and older retained records`() {
        enableCard()
        val newest = saveBank(LocalDate.of(2024, 5, 5))
        val olderCard = saveCard(LocalDate.of(2024, 5, 4), "COMPLETED", threshold = 0.3)
        val modernDate = LocalDate.of(2024, 5, 3)
        val modernCard = saveCard(modernDate, "COMPLETED", threshold = 0.3)
        val oldest = saveBank(LocalDate.of(2024, 5, 2))
        val modernTime = modernDate.atTime(14, 17, 33)
        jdbc.update(
            """UPDATE card_fiveclass_analysis SET dashboard_occurred_at = ?, dashboard_amount = ?,
                      dashboard_alert = ?, dashboard_history_count = ?, display_occurred_at = ?, display_name = ?
               WHERE id = ?""".trimIndent(),
            modernTime, "12000.25", true, 3, modernTime, "서점", modernCard,
        )

        val pages = (0..3).map { controller.list(null, null, it, 1) }
        assertEquals(listOf(newest, olderCard, modernCard, oldest), pages.map { it.items.single().id })
        assertTrue(pages.all { it.totalCount == 4 && it.alertCount == 2 })
        assertEquals("exact", pages[2].items.single().timePrecision)
        assertEquals("서점", pages[2].items.single().displayName)
        assertEquals("12000.25", pages[2].items.single().amount)
        assertEquals(listOf(olderCard, modernCard), controller.list(null, "true", 0, 10).items.map { it.id })
    }

    private fun enableCard() {
        CardFiveClassAnalysisRepository(jdbc, CardCalendarCandidateRepository(jdbc, mapper), "http://127.0.0.1:1").close()
    }

    private fun saveCard(date: LocalDate, state: String, threshold: Double?): String {
        val id = UUID.randomUUID().toString()
        val policy = if (threshold == null) "current_reference" else "configured"
        val transaction = mapOf(
            "승인일자" to date.toString().replace("-", ""),
            "승인시간대" to "14",
            "통합승인금액" to "12000.25",
            "가맹점KEY" to "private-merchant",
            "카드KEY" to "private-card",
        )
        val binding = mapper.writeValueAsBytes(listOf(
            "fiveclass-analysis-v1", "/api/card/fiveclass-candidate/analyses/configured", emptyMap<String, String>(),
            policy, CardCalendarTransaction.fields.map { transaction[it] },
        ))
        val hash = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(binding))
        val response = mapper.writeValueAsBytes(mapOf(
            "id" to id, "policyId" to policy, "policyVersion" to "stored-card-policy",
            "threshold" to threshold, "alert" to (threshold != null && 0.5 >= threshold),
            "historyCount" to 3,
            "modelResult" to mapOf(
                "riskScore" to 0.5,
                "observedContext" to mapOf("card_past_transaction_count" to 2, "merchant_past_transaction_count" to 1),
            ),
        ))
        jdbc.update(
            """INSERT INTO card_fiveclass_analysis
               (id, request_key, owner_token, state, lease_until, binding, binding_sha256, configured_threshold, response)
               VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?, ?)""".trimIndent(),
            id, id, id, state, binding, hash, threshold, response,
        )
        return id
    }

    private fun saveBank(date: LocalDate): String {
        val summary = BankPriorSummary(0, BigDecimal.ZERO, BigDecimal.ZERO, 0, 0, 0, 0, 0, null, null, null)
        val transaction = BankContextualTransaction(
            "private-source", "private-destination", "private-institution", "private-institution-2",
            "0", BigDecimal.TEN, 15, "1", date,
        )
        return contextual.save(
            transaction, 0.4, false, 0.6, "stored-bank-model", UUID.randomUUID().toString(), "request-hash",
            0, date.minusDays(90), "empty", "cold_start", "stored bank history", summary,
            mapper.writeValueAsString(summary.modelInput()), "bank-context-v1", "{}", emptyMap(), "{}", emptyMap(),
        ).decision.id
    }
}
